"""
The `detrend` module is the main one in ATTRICI. It provides the functionality for
detrending climatological data using statistical models.

Usage:
The `detrend` function needs to be called with an instance of the configuration
class `Config` to perform detrending on the specified dataset.

Example:
```python
from datetime import date
from pathlib import Path
from attrici.detrend import Config, detrend

config = Config(
    gmt_file=Path("./tests/data/20CRv3-ERA5_germany_ssa_gmt.nc"),
    input_file=Path("./tests/data/20CRv3-ERA5_germany_obs.nc"),
    variable="tas",
    output_dir=Path("./example-output"),
    start_date=date(2000, 1, 1),
    stop_date=date(2020, 12, 31),
    solver="pymc5"
)
detrend(config)
```

For the implementations of the used solvers, see `attrici.estimation`.

For command line usage, see `attrici.commands.detrend`.
"""

import gc
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import tomlkit
import xarray as xr
from loguru import logger
from tqdm import tqdm

from attrici.distributions import BernoulliGamma
from attrici.estimation.model import ModesDescription, fit_diagnostics
from attrici.util import get_data_provenance_metadata, timeit
from attrici.variables import create_variable


@dataclass
class Config:
    """Object to hold full configuration for a detrending run."""

    gmt_file: Path
    """Path to (SSA-smoothed) Global Mean Temperature file"""
    input_file: Path
    """Path to input file"""
    variable: str
    """Variable to detrend"""
    output_dir: Path
    """Output directory for the results"""
    gmt_variable: str = "tas"
    """Variable name in GMT file"""
    gmt_calibration_start: date | None = None
    """Optional start date for deriving GMT scaling"""
    gmt_calibration_stop: date | None = None
    """Optional stop date for deriving GMT scaling"""
    legacy_full_period_scaling: bool = False
    """Use v1.1.0 full-application scaling and Fourier bounds"""
    mask_file: Path | None = None
    """Optional path to file with masking information"""
    trace_file: Path | None = None
    """Optional path to file with trace from previous fit"""
    cells: list[tuple[float, float]] | None = None
    """Optional list of lat,lon tuples to process, otherwise all cells are processed"""
    modes: int | None = None
    """Number of modes for fourier series of model"""
    window_size: int | None = None
    """Size of the window around each day of the year"""
    bootstrap_sample_count: int = 0
    """Number of bootstrap samples"""
    overwrite: bool = False
    """Overwrite existing files"""
    write_trace: bool = False
    """Save trace to file"""
    fit_only: bool = False
    """Calculate fit only"""
    progressbar: bool = False
    """Show progress bar"""
    report_variables: list[str] | tuple[str] = ("all",)
    """List of variables to include in the output """
    seed: int = 0
    """Seed for deterministic randomisation"""
    solver: str = "pymc5"
    """Solver library for statistical modelling"""
    start_date: date | None = None
    """Optional start date YYYY-MM-DD"""
    stop_date: date | None = None
    """Optional stop date YYYY-MM-DD"""
    task_count: int = 1
    """"Number of tasks for parallel processing"""
    task_id: int = 0
    """Task ID for parallel processing"""
    timeout: int = 60 * 60
    """Maximum time in seconds for sampler for a single grid cell"""
    cache_dir: Path | None = None
    """Use cached results from this directory or write new ones"""
    compile_timeout: int = 600
    """Timeout for PyMC5 model compilation in s"""
    full_extrapolation: bool = False
    """Extrapolate few missing days of GMT instead of stretching it to the full time
    series"""
    legacy_rsds_scaling: bool = False
    """Use the previous fixed 0-501 scaling for rsds"""
    legacy_nu_priors: bool = False
    """Use v1.1.0 priors for pr and tasrange nu coefficients."""
    legacy_pr_missing_values: bool = False
    """Treat missing precipitation as dry days as in v1.1.0."""
    legacy_hurs_bounds: bool = False
    """Reject humidity above 100 percent as in v1.1.0."""
    legacy_quantile_mapping: bool = False
    """Use v1.1.0 CDF/PPF and precipitation mapping."""
    legacy_v1_1: bool = False
    """Enable the v1.1.0 model and mapping compatibility preset."""
    logp_threshold: float = -300
    """Replace cfact with original y values when cell logp is below this threshold"""

    def as_dict(self):
        """Return configuration object as dictionary"""
        return vars(self)

    def to_toml(self):
        """Return configuration object as TOML"""
        return tomlkit.dumps(
            {
                k: str(v) if isinstance(v, Path) else v
                for k, v in self.as_dict().items()
                if v is not None
            }
        )


def get_task_indices(indices_len, task_id, task_count):
    """
    Get the indices of the grid cells that this task should work on.

    Parameters
    ----------
    indices_len: int
        The number of grid cells
    task_id : int
        The task ID
    task_count : int
        The number of tasks

    Returns
    -------
    np.ndarray
        The indices of the grid cells that this task should work on
    """
    if task_id < 0 or task_id >= task_count:
        raise ValueError("Task ID must be between 0 and task count")

    if indices_len % (task_count) == 0:
        logger.info("Grid cells can be equally distributed to tasks")
        calls_per_arrayjob = np.ones(task_count) * indices_len // (task_count)
    else:
        logger.info(
            "Number of tasks not a divisor of number of grid cells"
            " - some tasks will be empty"
        )
        calls_per_arrayjob = np.ones(task_count) * indices_len // (task_count) + 1
        discarded_jobs = np.where(np.cumsum(calls_per_arrayjob) > indices_len)
        calls_per_arrayjob[discarded_jobs] = 0
        calls_per_arrayjob[discarded_jobs[0][0]] = (
            indices_len - calls_per_arrayjob.sum()
        )

    # Calculate the starting and ending values for this task based
    # on the task id and the number of runs per task.
    cum_calls_per_arrayjob = calls_per_arrayjob.cumsum(dtype=int)
    start_num = 0 if task_id == 0 else cum_calls_per_arrayjob[task_id - 1]
    end_num = cum_calls_per_arrayjob[task_id] - 1
    if end_num < start_num:
        logger.info("No runs assigned for this task")
    else:
        logger.info(
            "This is task {} which will do runs {} to {}",
            task_id,
            start_num,
            end_num,
        )
    return np.arange(start_num, end_num + 1)


def save_compressed_netcdf(ds, filename, chunks=None, encoding=None):
    """
    Save an xarray Dataset to a compressed NetCDF file.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset to be saved.
    filename : str or Path
        The filename or path where the NetCDF file will be saved.
    chunks : dict, optional
        Dictionary specifying the chunk sizes for each dimension.
        If `None`, no chunking is applied.
    encoding : dict, optional
        Dictionary specifying the encoding options for each variable.
        If `None`, default encoding is used.
    """

    def _get_full_encoding(varname):
        """
        Get the full encoding for a variable.

        Parameters
        ----------
        varname : str
            The name of the variable

        Returns
        -------
        dict
            The full encoding for the variable
        """
        enc = encoding.get(varname, {})
        enc["zlib"] = ds[varname].dtype.kind not in "OUS"
        chunks = ds[varname].chunks
        if chunks is not None:
            enc["chunksizes"] = list(c[0] for c in chunks)
        return enc

    def _ensure_cf_latlon_attrs(ds):
        cf_attrs = {
            "lat": {
                "standard_name": "latitude",
                "long_name": "Latitude",
                "units": "degrees_north",
                "axis": "Y",
            },
            "lon": {
                "standard_name": "longitude",
                "long_name": "Longitude",
                "units": "degrees_east",
                "axis": "X",
            },
        }
        for coord, attrs in cf_attrs.items():
            if coord in ds.coords:
                ds[coord].attrs = {**attrs, **ds[coord].attrs}
        return ds

    if encoding is None:
        encoding = {}
    if chunks is not None:
        ds = ds.chunk(chunks)
    ds = _ensure_cf_latlon_attrs(ds)
    ds.reset_coords(drop=True).to_netcdf(
        filename,
        encoding={varname: _get_full_encoding(varname) for varname in ds.data_vars},
    )


def scale_gmt_to_calibration_period(
    gmt_on_obs_times, calibration_start=None, calibration_stop=None
):
    """
    Scale GMT using min/max from the calibration period only.

    The returned data still covers the full application period so it can be used for
    counterfactual mapping outside the fitted period.
    """
    if calibration_start is None and calibration_stop is None:
        gmt_calibration = gmt_on_obs_times
    else:
        gmt_calibration = gmt_on_obs_times
        if calibration_start is not None:
            gmt_calibration = gmt_calibration.isel(
                time=gmt_calibration.time >= np.datetime64(calibration_start)
            )
        if calibration_stop is not None:
            gmt_calibration = gmt_calibration.isel(
                time=gmt_calibration.time <= np.datetime64(calibration_stop)
            )
    if len(gmt_calibration) == 0:
        raise ValueError("No GMT data in calibration period")

    gmt_min = gmt_calibration.min()
    gmt_scale = gmt_calibration.max() - gmt_min
    if gmt_scale.item() == 0:
        return xr.zeros_like(gmt_on_obs_times)
    return (gmt_on_obs_times - gmt_min) / gmt_scale


def write_trace(config, trace, lat, lon):
    """
    Write the trace data, i.e. the result from fitting to the data, to a NetCDF file.

    Parameters
    ----------
    config : Config
        Configuration object
    trace : dict
        Trace data dictionary
    lat : float
        Latitude of the cell
    lon : float
        Longitude of the cell
    """
    trace_filename = (
        Path(config.output_dir)
        / "trace"
        / config.variable
        / f"lat_{lat:g}"
        / f"trace_lat{lat:g}_lon{lon:g}.nc"
    )
    trace_filename.parent.mkdir(parents=True, exist_ok=True)
    trace_ds = xr.Dataset(
        coords={"lat": [lat], "lon": [lon]},
    )
    for k, v in trace.items():
        d = xr.DataArray(v)
        for dim in list(d.dims):
            d = d.rename({dim: f"{k}_{dim}"})
        # lat lon dimensions are assumed to be the last dimension in the merge script
        trace_ds[k] = d.expand_dims(dim=("lat", "lon")).transpose(..., "lat", "lon")
    trace_ds.attrs = get_data_provenance_metadata(attrici_config=config.to_toml())
    save_compressed_netcdf(trace_ds, trace_filename)

    logger.info("Saved trace to {}", trace_filename)


def goodness_of_fit(distribution, observed, valid, dry=None, seed=0):
    """Compare the observations' fitted CDF probabilities with Uniform(0, 1).
    Return the Kolmogorov-Smirnov statistic: the largest absolute difference
    between their empirical CDF and the uniform CDF, or NaN for empty/invalid data.
    """
    quantiles = np.asarray(distribution.cdf(observed)).copy()
    if isinstance(distribution, BernoulliGamma):
        probabilities = np.broadcast_to(distribution.p, quantiles.shape)
        quantiles[dry] = (
            np.random.default_rng(seed).random(np.count_nonzero(dry))
            * probabilities[dry]
        )
    quantiles = quantiles[np.asarray(valid, dtype=bool)]
    if (
        not quantiles.size
        or not np.isfinite(quantiles).all()
        or np.any((quantiles < 0) | (quantiles > 1))
    ):
        return np.nan
    quantiles.sort()
    n = quantiles.size
    return float(
        max(
            np.max(np.arange(1, n + 1) / n - quantiles),
            np.max(quantiles - np.arange(n) / n),
        )
    )


def fit_and_detrend_cell(
    config, data, predictor, subset_times, model_class, trace=None
):
    """
    Fit the model to the data and perform quantile mapping for a single grid cell.

    Parameters
    ----------
    config : Config
        Configuration object
    data : xarray.DataArray
        The time series for the grid cell (including time, lat, lon dimensions)
    predictor : xarray.DataArray
        The predictor time series (e.g. global mean temperature; including time
        dimension)
    subset_times : xarray.DataArray
        The subset of time points to use
    model_class : class
        The class of the model to use (e.g. `attrici.estimation.ModelPymc5`)
    trace : dict, optional
        The trace data dictionary (if fitting was already done)
    """
    lat = data.lat.item()
    lon = data.lon.item()

    # set random seed individually for each cell - always use numpy random functions!
    # (to avoid dependency on parallelization or processing order)
    np.random.seed((config.seed + int(lat * 1e9) + int(lon * 1e6)) % 2**32)

    if not config.fit_only:
        output_filename = (
            Path(config.output_dir)
            / "timeseries"
            / config.variable
            / f"lat_{lat:g}"
            / f"ts_lat{lat:g}_lon{lon:g}.nc"
        )

        if output_filename.exists():
            if config.overwrite:
                logger.warning(
                    "Existing data in {} will be overwritten", output_filename
                )
            else:
                logger.warning(
                    "Existing data in {} found. Calculation skipped", output_filename
                )
                return
        elif config.overwrite:
            logger.warning(
                "No existing data in {}. Running calculation", output_filename
            )

    data[np.isinf(data)] = np.nan

    variable = create_variable(
        config.variable,
        data,
        legacy_rsds_scaling=config.legacy_rsds_scaling or config.legacy_v1_1,
        legacy_pr_missing_values=config.legacy_pr_missing_values or config.legacy_v1_1,
        legacy_hurs_bounds=config.legacy_hurs_bounds or config.legacy_v1_1,
        calibration_times=None if config.legacy_full_period_scaling else subset_times,
    )

    scale = np.asarray(variable.scaling.get("scale", 1))
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        logger.warning("Invalid scaling for lat,lon {:g},{:g} - skipping", lat, lon)
        return

    if not np.isfinite(variable.y_scaled).any().item():
        logger.warning("No valid data for lat,lon {:g},{:g} - skipping", lat, lon)
        return

    if trace is not None:
        original_scaling = variable.scaling
        variable.scaling = {
            k[len("scaling_") :]: v
            for k, v in trace.items()
            if k.startswith("scaling_")
        }

        if set(original_scaling) != set(variable.scaling):
            raise ValueError(
                "Trace scaling is incompatible with this variable configuration"
            )
        saved_scale = np.asarray(variable.scaling.get("scale", 1))
        if not np.isfinite(saved_scale).all() or np.any(saved_scale <= 0):
            raise ValueError("Trace scaling must be finite and positive")
        if not np.isfinite(variable.scaling.get("datamin", 0)).all():
            raise ValueError("Trace scaling minimum must be finite")
        # Keep masked values while expressing observations in the fitted scale.
        variable.y_scaled = (
            variable.y_scaled * original_scaling.get("scale", 1)
            + original_scaling.get("datamin", 0)
            - variable.scaling.get("datamin", 0)
        ) / variable.scaling.get("scale", 1)

    statistical_model = variable.create_model(
        model_class,
        predictor.sel(time=subset_times),
        modes=ModesDescription(
            number=config.modes,
            reference_time=data.time.min()
            if config.legacy_full_period_scaling
            else np.asarray(subset_times).min(),
            legacy_nu_priors=config.legacy_nu_priors or config.legacy_v1_1,
            legacy_period_end=(
                data.time.max()
                if config.legacy_full_period_scaling
                else np.asarray(subset_times).max()
            )
            if config.legacy_v1_1
            else None,
            legacy_bernoulli=config.legacy_v1_1,
        ),
        window_size=config.window_size,
    )

    if trace is None:
        logger.info("Starting fitting")
        trace = statistical_model.fit_cached(
            # the following are used to define the result from the cache perspective
            # (hence, changes in these would result in new computation)
            {
                "legacy_full_period_scaling": config.legacy_full_period_scaling,
                "legacy_fourier_calculation": config.legacy_v1_1,
                "legacy_rsds_scaling": config.legacy_rsds_scaling or config.legacy_v1_1,
                "legacy_nu_priors": config.legacy_nu_priors or config.legacy_v1_1,
                "legacy_pr_missing_values": config.legacy_pr_missing_values
                or config.legacy_v1_1,
                "variable": config.variable,
                "data": data.values,
                "time": data.time.values,
                "cell": (lat, lon),
                "modes": config.modes,
                "window_size": config.window_size,
                "predictor": predictor.values,
                "predictor_time": predictor.time.values,
                "seed": config.seed,
                "solver": config.solver,
                "subset_times": np.asarray(subset_times),
            },
            cache_dir=config.cache_dir,
            timeout=config.timeout,
            progressbar=config.progressbar,
        )

    if config.write_trace:
        for k, v in variable.scaling.items():
            trace[f"scaling_{k}"] = v
        write_trace(config, trace, lat, lon)

    if config.fit_only:
        return

    # Evaluate likelihood before prediction changes the PyMC predictor data.
    log_likelihood = None
    if config.solver == "pymc3" and "log_likelihood" in config.report_variables:
        raise ValueError("log_likelihood is not supported by the pymc3 solver")
    if config.solver != "pymc3" and (
        "all" in config.report_variables or "log_likelihood" in config.report_variables
    ):
        log_likelihood = statistical_model.estimate_log_likelihood(trace)

    logger.info("Starting quantile mapping")

    distribution_ref = statistical_model.estimate_distribution(
        trace, predictor=predictor, progressbar=config.progressbar
    )

    predictor_cfact = predictor.copy()
    predictor_cfact[:] = 0
    distribution_cfact = statistical_model.estimate_distribution(
        trace, predictor=predictor_cfact, progressbar=config.progressbar
    )

    def log_invalid_count(indices, name):
        """
        Log the number of invalid values from quantile mapping.

        Parameters
        ----------
        indices : xarray.DataArray or numpy.ndarray
            Boolean array indicating the positions of invalid values.
        name : str
            Name of the type of invalid values (e.g., "NaN", "Inf").
        """
        count = indices.sum().item()
        if count > 0:
            logger.info(
                "There are {} {} values from quantile mapping"
                " (replaced with original value)",
                count,
                name,
            )

    cfact_scaled = variable.y_scaled.astype(np.float64)
    cfact_scaled[:] = variable.quantile_mapping(
        distribution_ref,
        distribution_cfact,
        legacy=config.legacy_quantile_mapping or config.legacy_v1_1,
    )
    cfact = variable.rescale(cfact_scaled)
    cfact.attrs = data.attrs

    mapping_nonfinite = (
        np.isfinite(data.values)
        & np.isfinite(variable.y_scaled.values)
        & ~np.isfinite(cfact.values)
    )
    observation_replaced = ~np.isfinite(cfact.values)
    replaced = np.zeros_like(cfact)
    indices = cfact.isnull()
    cfact[indices] = data[indices]
    replaced[indices] = np.nan
    log_invalid_count(indices, "NaN")

    indices = cfact.isin([np.inf])
    cfact[indices] = data[indices]
    replaced[indices] = np.inf
    log_invalid_count(indices, "Inf")

    indices = cfact.isin([-np.inf])
    cfact[indices] = data[indices]
    replaced[indices] = -np.inf
    log_invalid_count(indices, "-Inf")

    logp = statistical_model.estimate_logp(trace)

    if not config.legacy_v1_1 and logp < config.logp_threshold:
        logger.info(
            "Cell lat,lon {:g},{:g} has logp {} below threshold {}; "
            "replacing cfact with original values",
            lat,
            lon,
            logp,
            config.logp_threshold,
        )
        cfact[:] = data
        observation_replaced[:] = True

    # check if resulting data is also valid
    variable.validate(cfact)

    logger.info("Writing output")

    def array_on_cell(d, **kwargs):
        """
        Create a DataArray with the given data on the cell dimensions.

        Parameters
        ----------
        d : xarray.DataArray or numpy.ndarray or list[float]
            The data to put on the cell
        kwargs : dict, optional
            Additional arguments passed on to `xr.DataArray`

        Returns
        -------
        xarray.DataArray
            The data array with the data on the cell
        """
        if isinstance(d, xr.DataArray):
            d = d.expand_dims(dim=("lat", "lon"), axis=(1, 2))
        else:
            d = d.reshape((len(data.time), 1, 1))
        return xr.DataArray(
            d,
            coords={"time": data.time, "lat": [data.lat], "lon": [data.lon]},
            dims=("time", "lat", "lon"),
            **kwargs,
        )

    ds = xr.Dataset(
        {
            "y": array_on_cell(data, attrs=data.attrs),
            "gmt_scaled": predictor,
            "y_scaled": array_on_cell(variable.y_scaled),
            "cfact_scaled": array_on_cell(cfact_scaled),
            "cfact": array_on_cell(cfact, attrs=data.attrs),
            "logp": xr.DataArray(
                [[logp]],
                coords={"lat": [data.lat], "lon": [data.lon]},
                dims=("lat", "lon"),
            ),
            "replaced": array_on_cell(replaced),
        },
    )
    if "all" in config.report_variables or "gof_ks" in config.report_variables:
        fit_distribution = statistical_model.estimate_distribution(
            trace,
            predictor=predictor.sel(time=subset_times),
            progressbar=config.progressbar,
        )
        fit_data = data.sel(time=subset_times)
        fit_observed = variable.y_scaled.sel(time=subset_times)
        valid = np.isfinite(fit_data)
        if config.variable != "pr":
            valid &= np.isfinite(fit_observed)
        distance = goodness_of_fit(
            fit_distribution,
            fit_observed,
            valid,
            dry=np.asarray(fit_data <= variable.THRESHOLD)
            if config.variable == "pr"
            else None,
            seed=config.seed,
        )
        ds["gof_ks"] = xr.DataArray(
            [[distance]],
            coords={"lat": [data.lat], "lon": [data.lon]},
            dims=("lat", "lon"),
            attrs={
                "long_name": "Fitting-period PIT Kolmogorov-Smirnov distance",
                "units": "1",
                "description": "Smaller is better; descriptive distance, no p-value",
            },
        )
    if log_likelihood is not None:
        ds["log_likelihood"] = xr.DataArray(
            [[log_likelihood]],
            coords={"lat": [data.lat], "lon": [data.lon]},
            dims=("lat", "lon"),
        )
    diagnostic_values = fit_diagnostics(None)
    diagnostic_values["fit_message"] = "Unavailable in supplied trace"
    diagnostic_values.update({k: trace[k] for k in diagnostic_values if k in trace})
    for key, value in diagnostic_values.items():
        ds[key] = xr.DataArray(
            np.asarray(value).reshape(1, 1),
            coords={"lat": [data.lat], "lon": [data.lon]},
            dims=("lat", "lon"),
        )
    ds["fit_converged"].attrs.update(
        flag_values=np.array([-1, 0, 1], dtype="int8"),
        flag_meanings="unknown not_converged converged",
    )
    ds["fit_gradient_max_abs"].attrs["description"] = (
        "Maximum absolute optimizer-reported objective gradient in solver "
        "parameter coordinates; not comparable across backends/scalings"
    )
    ds["mapping_nonfinite"] = array_on_cell(
        mapping_nonfinite.astype("int8"),
        attrs={"description": "Non-finite mapping of an eligible observation"},
    )
    ds["observation_replaced"] = array_on_cell(
        observation_replaced.astype("int8"),
        attrs={"description": "Observation fallback applied"},
    )
    for k, v in distribution_ref.__dict__.items():
        ds[k] = array_on_cell(v)
    for k, v in distribution_cfact.__dict__.items():
        ds[f"{k}_cfact"] = array_on_cell(v)
    if "all" not in config.report_variables:
        ds = ds[config.report_variables]

    output_filename.parent.mkdir(parents=True, exist_ok=True)
    ds.attrs = get_data_provenance_metadata(attrici_config=config.to_toml())
    save_compressed_netcdf(
        ds,
        output_filename,
        chunks={"time": "auto", "lat": 1, "lon": 1},
        encoding={"replaced": {"_FillValue": 0}},
    )
    logger.info("Saved timeseries to {}", output_filename)

    if config.bootstrap_sample_count > 0:
        if (
            np.any(subset_times != data.time)
            or np.any(subset_times != predictor.time)
            or len(subset_times) != len(data.time)
            or len(subset_times) != len(predictor.time)
        ):
            raise ValueError("Bootstrap can only be done on full time series")

        logger.info("Starting block bootstrap")

        # create blocks of indices of data points for each year, i.e. a list of lists of
        # indices, each list containing the indices of the data points for one year
        blocks = [
            block_indices
            for year, block_indices in sorted(
                data.time.groupby("time.year").groups.items(),
                key=lambda group: group[0],
            )
        ]

        def get_random_block_indices(target_length):
            """
            Get data point indices from a random block while adjusting for target
            block length.

            Parameters
            ----------
            target_length : int
                The target length of the block

            Returns
            -------
            np.ndarray
                The indices of the data points from the block
            """
            block = np.random.randint(0, len(blocks))
            block_indices = blocks[block]
            if len(block_indices) < target_length:
                # due to different lengths of years, we might need to take some indices
                # from the neighbouring blocks
                missing = target_length - len(block_indices)
                if block >= len(blocks) - 1:
                    # last block -> take some indices from the block before
                    block_indices = np.concatenate(
                        (blocks[block - 1][-missing:], block_indices)
                    )
                else:
                    # otherwise take some indices from the next block
                    block_indices = np.concatenate(
                        (block_indices, blocks[block + 1][:missing])
                    )
            return block_indices[:target_length]

        original_y_scaled = variable.y_scaled.copy()
        original_quantiles = distribution_ref.cdf(original_y_scaled)
        bootstrapped_expected_values = []
        bootstrap_replaced = np.zeros_like(original_y_scaled)
        for _ in tqdm(range(config.bootstrap_sample_count)):
            # we here generate bootstrapped data by reshuffling the quantiles of the
            # original data in blocks of one year each
            new_quantiles = np.concatenate(
                [
                    original_quantiles[get_random_block_indices(len(block_indices))]
                    for block_indices in blocks
                ]
            )
            # then we derive new data time series from the bootstrapped quantiles
            # by inverting the CDF as for each original time step, i.e. deriving
            # sampling from the original distribution according to the shuffled
            # quantiles
            variable.y_scaled.values = distribution_ref.invcdf(new_quantiles)

            # some derived values might be out of bounds or NaN/Inf, so we replace them
            # with the original values (and count how often this happens)
            invalid_indices = np.isnan(variable.y_scaled) | np.isinf(variable.y_scaled)
            bootstrap_replaced[invalid_indices] += 1
            variable.y_scaled[invalid_indices] = original_y_scaled[invalid_indices]

            # now we fit the model to the bootstrapped data and derive the expected
            # values from the fitted distributions
            statistical_model = variable.create_model(
                model_class,
                predictor,
                modes=ModesDescription(
                    number=config.modes,
                    reference_time=predictor.time.min(),
                    legacy_nu_priors=config.legacy_nu_priors or config.legacy_v1_1,
                    legacy_period_end=data.time.max() if config.legacy_v1_1 else None,
                    legacy_bernoulli=config.legacy_v1_1,
                ),
                window_size=config.window_size,
            )
            new_trace = statistical_model.fit()
            new_distribution = statistical_model.estimate_distribution(
                new_trace, predictor=predictor
            )
            bootstrapped_expected_values.append(
                variable.rescale(new_distribution.expectation())
            )

        # quantiles to calculate for the bootstrapped expected values
        quantiles = [0, 0.01, 0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975, 0.99, 1]
        bootstrap = xr.Dataset(
            {
                # expected values from the distribution fit to the original data
                "expected_values": array_on_cell(
                    variable.rescale(distribution_ref.expectation()), attrs=data.attrs
                ),
                # standard deviation of the expected values from the distribution fit to
                # the bootstrapped data
                "bootstrap_std": array_on_cell(
                    np.std(bootstrapped_expected_values, axis=0), attrs=data.attrs
                ),
                # mean of the expected values from the distribution fit to the
                # bootstrapped data
                "bootstrap_mean": array_on_cell(
                    np.mean(bootstrapped_expected_values, axis=0), attrs=data.attrs
                ),
                # quantiles of the expected values from the distribution fit to the
                # bootstrapped data
                "bootstrap_quantiles": xr.DataArray(
                    np.asarray(
                        [
                            np.percentile(bootstrapped_expected_values, q * 100, axis=0)
                            for q in quantiles
                        ]
                    ).reshape((len(quantiles), len(data.time), 1, 1)),
                    coords={
                        "quantile": quantiles,
                        "time": data.time,
                        "lat": [data.lat],
                        "lon": [data.lon],
                    },
                    dims=("quantile", "time", "lat", "lon"),
                    attrs=data.attrs,
                ),
                # number of times a value was replaced in the bootstrapping process
                # (i.e. the number of times the value was NaN or Inf)
                "bootstrap_replaced": array_on_cell(bootstrap_replaced),
            }
        )

        bootstrap.attrs = get_data_provenance_metadata(attrici_config=config.to_toml())
        bootstrap_filename = (
            Path(config.output_dir)
            / "bootstrap"
            / config.variable
            / f"lat_{lat:g}"
            / f"bootstrap_lat{lat:g}_lon{lon:g}.nc"
        )
        bootstrap_filename.parent.mkdir(parents=True, exist_ok=True)
        save_compressed_netcdf(
            bootstrap,
            bootstrap_filename,
            chunks={"quantile": "auto", "time": "auto", "lat": 1, "lon": 1},
        )
        logger.info("Saved bootstrap to {}", bootstrap_filename)


@timeit
def detrend(config: Config):
    """
    Run the detrending process, i.e. load the data, fit the model, perform quantile
    mapping, and save the results.

    Parameters
    ----------
    config : Config
        Configuration object
    """
    logger.info("Detrending with config:\n{}", config.to_toml())

    if (config.modes is None) == (config.window_size is None):
        raise ValueError("Exactly one of `modes` and `window_size` must be set")
    if config.window_size is not None and config.window_size % 2 == 0:
        raise ValueError("Window size must be an odd number")

    with xr.open_dataset(config.gmt_file) as gmt_dataset:
        gmt = gmt_dataset[config.gmt_variable].load()

    # check dimensions and for valid values
    if gmt.dims != ("time",):
        raise ValueError("GMT data must have dimension 'time'")
    if np.any(np.isnan(gmt)) or np.any(np.isinf(gmt)):
        raise ValueError("GMT data must not contain NaN or infinite values")

    obs_dataset = xr.open_dataset(config.input_file)
    obs_data = obs_dataset[config.variable]

    # Compact CDO selections store latitude/longitude on a shared cell dimension.
    compact_cells = set(obs_data.dims) == {"time", "ncells"}
    if compact_cells:
        if obs_data.lat.dims != ("ncells",) or obs_data.lon.dims != ("ncells",):
            raise ValueError("Compact inputs need latitude/longitude for each cell")
    elif "lat" not in obs_data.dims or "lon" not in obs_data.dims:
        if "latitude" in obs_data.dims and "longitude" in obs_data.dims:
            obs_data = obs_data.rename({"latitude": "lat", "longitude": "lon"})
        else:
            raise ValueError(
                "Input data must have lat and lon dimensions(or latitude and longitude)"
            )
    if not compact_cells and set(obs_data.dims) != {"lat", "lon", "time"}:
        raise ValueError("Input data must have dimensions lat, lon, time")

    if compact_cells:
        obs_data = obs_data.set_index(ncells=["lat", "lon"]).rename(ncells="latlon")
        if not obs_data.indexes["latlon"].is_unique:
            raise ValueError("Compact inputs contain duplicate cell coordinates")
    else:
        obs_data = obs_data.stack(latlon=("lat", "lon"))

    if config.cells:
        try:
            obs_data = obs_data.sel(latlon=[(lat, lon) for lat, lon in config.cells])
        except KeyError as e:
            logger.error("Not all cells could be found in input data")
            raise e

    if config.mask_file:
        with xr.open_dataset(config.mask_file) as mask_file:
            mask = mask_file["mask"].stack(latlon=("lat", "lon"))
            mask = mask.where(mask == 1).dropna("latlon")["latlon"].values
        obs_data = obs_data.sel(latlon=mask)

    startdate = config.start_date
    if startdate is None:
        startdate = obs_data.time[0]
    else:
        startdate = np.datetime64(startdate)
    stopdate = config.stop_date
    if stopdate is None:
        stopdate = obs_data.time[-1]
    else:
        stopdate = np.datetime64(stopdate)

    subset_times = obs_data.time[
        (obs_data.time >= startdate) & (obs_data.time <= stopdate)
    ]

    if len(subset_times) == 0:
        raise ValueError("No observations in fitting period")

    calibration_start = config.gmt_calibration_start
    calibration_stop = config.gmt_calibration_stop
    if not config.legacy_full_period_scaling:
        if calibration_start is None:
            calibration_start = config.start_date
        if calibration_stop is None:
            calibration_stop = config.stop_date
    calibrated = calibration_start is not None or calibration_stop is not None
    if calibrated or config.full_extrapolation:
        if len(gmt.time) <= 1:
            raise ValueError(
                "GMT file must have at least 2 time steps to derive interval"
            )
        if (gmt.time.diff("time") <= np.timedelta64(0, "ns")).any() or (
            obs_data.time.diff("time") <= np.timedelta64(0, "ns")
        ).any():
            raise ValueError(
                "GMT and observation timestamps must be strictly increasing"
            )
        # As in v1.1.0-extended, allow one equidistant GMT sampling interval.
        tolerance = gmt.time[1] - gmt.time[0]
        if (
            abs(gmt.time.min() - obs_data.time.min()) > tolerance
            or abs(gmt.time.max() - obs_data.time.max()) > tolerance
        ):
            raise ValueError(
                "GMT and observations must cover the same period "
                "within one GMT interval"
            )
        if config.full_extrapolation:
            gmt_on_obs_times = gmt.interp(
                time=obs_data.time, kwargs={"fill_value": "extrapolate"}
            )
        else:
            gmt_on_obs_times = gmt.interp(
                time=obs_data.time,
                kwargs={
                    "fill_value": (gmt.values[0], gmt.values[-1]),
                    "bounds_error": False,
                },
            )
        if calibration_stop is not None:
            stop = np.datetime64(calibration_stop)
            calibration_gmt = gmt.sel(time=slice(None, stop))
            if not len(calibration_gmt.time):
                raise ValueError("No GMT samples on or before calibration stop")
            gmt_on_obs_times = gmt_on_obs_times.where(
                obs_data.time > stop,
                calibration_gmt.interp(
                    time=obs_data.time,
                    kwargs={
                        "fill_value": (
                            calibration_gmt.values[0],
                            calibration_gmt.values[-1],
                        ),
                        "bounds_error": False,
                    },
                ),
            )
    else:
        t_scaled = (obs_data.time - obs_data.time.min()) / (
            obs_data.time.max() - obs_data.time.min()
        )
        gmt_on_obs_times = xr.DataArray(
            np.interp(t_scaled, np.linspace(0, 1, len(gmt)), gmt),
            coords={"time": obs_data.time},
            dims="time",
        )
    gmt_scaled = scale_gmt_to_calibration_period(
        gmt_on_obs_times,
        calibration_start=calibration_start,
        calibration_stop=calibration_stop,
    )

    if config.solver == "pymc5":
        from attrici.estimation.model_pymc5 import ModelPymc5, initialize

        initialize(config.compile_timeout, use_tmp_compiledir=config.task_count > 1)
        model_class = ModelPymc5
    elif config.solver == "scipy":
        from attrici.estimation.model_scipy import ModelScipy

        model_class = ModelScipy
    elif config.solver == "pymc3":
        from attrici.estimation.model_pymc3 import ModelPymc3, initialize

        initialize(config.compile_timeout, use_tmp_compiledir=config.task_count > 1)
        model_class = ModelPymc3
    else:
        raise ValueError(f"Unknown solver {config.solver}")

    trace_dataset = None
    if config.trace_file:
        trace_dataset = xr.open_dataset(config.trace_file)
        trace = trace_dataset.stack(latlon=("lat", "lon")).sel(latlon=obs_data.latlon)
        if config.write_trace:
            logger.warning("Ignoring --write-trace as trace file is provided")
            config.write_trace = False
    else:
        trace = None

    if config.fit_only and not config.write_trace:
        logger.warning(
            "Fitting only, but no trace file will be written (forgot --write-trace?)"
        )

    logger.info("A total of {} grid cells to estimate", len(obs_data.latlon))

    indices = get_task_indices(len(obs_data.latlon), config.task_id, config.task_count)
    for i, latlon in enumerate(indices):
        data = obs_data.isel(latlon=latlon)

        logger.info(
            "This is task {} working on lat,lon {:g},{:g} (cell {}/{})",
            config.task_id,
            data.lat.item(),
            data.lon.item(),
            i + 1,
            len(indices),
        )

        if trace is not None:
            cell_trace = {
                k: v.values for k, v in trace.sel(latlon=data.latlon).data_vars.items()
            }
            logger.info("Using trace from previous fit")
        else:
            cell_trace = None

        try:
            fit_and_detrend_cell(
                config,
                data,
                predictor=gmt_scaled,
                subset_times=subset_times,
                model_class=model_class,
                trace=cell_trace,
            )
        finally:
            del data
            del cell_trace
            gc.collect()

    if trace_dataset is not None:
        trace_dataset.close()
    obs_dataset.close()
