import importlib
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import netCDF4  # noqa Used to suppress warning https://github.com/pydata/xarray/issues/7259
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from loguru import logger

from attrici.detrend import Config

solvers = []
if importlib.util.find_spec("pymc3") is not None:
    solvers.append("pymc3")
if importlib.util.find_spec("pymc") is not None:
    solvers.append("pymc5")
if len(solvers) == 0:
    raise ImportError("Neither PyMC3 nor PyMC5 could be imported")


def detrend_run(variable_name, solver, tmp_path):
    command = [
        sys.executable,
        "-m",
        "attrici",
        "detrend",
        "--gmt-file",
        "./tests/data/20CRv3-ERA5_germany_ssa_gmt.nc",
        "--input-file",
        "./tests/data/20CRv3-ERA5_germany_obs.nc",
        "--mask-file",
        "./tests/data/mask_lat50.75_lon9.25.nc",
        "--output-dir",
        str(tmp_path),
        "--legacy-v1-1",
        "--legacy-full-period-scaling",
        "--variable",
        variable_name,
        "--stop-date",
        "2021-12-31",
        "--report-variables",
        "y",
        "cfact",
        "logp",
        "--solver",
        solver,
        "--overwrite",
    ]

    logger.info("Running command: {}", " ".join(command))

    status = subprocess.run(command, check=False)
    status.check_returncode()

    desired = pd.read_hdf(
        f"./tests/data/20CRv3-ERA5_germany_target_{variable_name}_lat50.75_lon9.25.h5"
    )
    desired = desired.set_index(desired.ds)
    desired.index.name = "time"
    desired = desired.drop("ds", axis=1)

    if variable_name == "rsds":
        with np.load("tests/data/v1.1.0_rsds_lat50.75_lon9.25.npz") as reference:
            desired["cfact"] = reference["cfact"]
            desired["logp"] = reference["logp"].item()

    actual = xr.load_dataset(
        f"{tmp_path}/timeseries/{variable_name}/lat_50.75/ts_lat50.75_lon9.25.nc"
    ).to_dataframe()

    return actual, desired


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.slow
def test_detrend_run_tas(solver, tmp_path):
    actual, desired = detrend_run("tas", solver, tmp_path)
    np.testing.assert_allclose(actual.cfact, desired.cfact)
    np.testing.assert_allclose(actual.y, desired.y)
    np.testing.assert_allclose(actual.logp, desired.logp)


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.slow
def test_detrend_run_tasskew(solver, tmp_path):
    actual, desired = detrend_run("tasskew", solver, tmp_path)
    np.testing.assert_allclose(actual.cfact, desired.cfact)
    np.testing.assert_allclose(actual.y, desired.y)
    np.testing.assert_allclose(actual.logp, desired.logp)


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.slow
def test_detrend_run_tasrange(solver, tmp_path):
    # Unit of tasrange: K
    actual, desired = detrend_run("tasrange", solver, tmp_path)
    np.testing.assert_allclose(actual.cfact, desired.cfact, rtol=1e-06, atol=1e-05)
    np.testing.assert_allclose(actual.y, desired.y)

    np.testing.assert_allclose(actual.logp, desired.logp)


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.slow
def test_detrend_run_pr(solver, tmp_path):
    # Unit of pr: kg m-2 s-1
    actual, desired = detrend_run("pr", solver, tmp_path)

    # Days with rain in both
    data = pd.DataFrame(
        {"actual": actual.cfact.values, "desired": desired.cfact.values}
    )
    test_data = data[(data.actual > 0) & (data.desired > 0)]
    np.testing.assert_allclose(test_data.actual, test_data.desired, atol=1e-07)

    # Days with rain in one dataset should have no or little rain in the other
    test_data = data[(data.actual <= 0) | (data.desired <= 0)]
    np.testing.assert_allclose(test_data.actual, test_data.desired, atol=1e-05)

    np.testing.assert_allclose(actual.y, desired.y)

    np.testing.assert_allclose(actual.logp, desired.logp, atol=1e-05)


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.slow
def test_detrend_run_ps(solver, tmp_path):
    actual, desired = detrend_run("ps", solver, tmp_path)
    np.testing.assert_allclose(actual.cfact, desired.cfact)
    np.testing.assert_allclose(actual.y, desired.y)
    np.testing.assert_allclose(actual.logp, desired.logp)


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.slow
def test_detrend_run_hurs(solver, tmp_path):
    actual, desired = detrend_run("hurs", solver, tmp_path)
    np.testing.assert_allclose(actual.cfact, desired.cfact)
    np.testing.assert_allclose(actual.y, desired.y)
    np.testing.assert_allclose(actual.logp, desired.logp)


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.slow
def test_detrend_run_rsds(solver, tmp_path):
    actual, desired = detrend_run("rsds", solver, tmp_path)
    np.testing.assert_allclose(actual.cfact, desired.cfact, atol=1e-05)
    np.testing.assert_allclose(actual.y, desired.y)
    np.testing.assert_allclose(actual.logp, desired.logp)


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.slow
def test_detrend_run_rlds(solver, tmp_path):
    actual, desired = detrend_run("rlds", solver, tmp_path)
    np.testing.assert_allclose(actual.cfact, desired.cfact)
    np.testing.assert_allclose(actual.y, desired.y)
    np.testing.assert_allclose(actual.logp, desired.logp)


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.slow
def test_detrend_run_sfc_wind(solver, tmp_path):
    actual, desired = detrend_run("sfcWind", solver, tmp_path)
    np.testing.assert_allclose(actual.cfact, desired.cfact, rtol=1e-06)
    np.testing.assert_allclose(actual.y, desired.y)
    np.testing.assert_allclose(actual.logp, desired.logp)


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.slow
def test_saved_trace_preserves_overlap_with_different_application_scaling(
    solver, tmp_path
):
    with xr.open_dataset("tests/data/20CRv3-ERA5_germany_obs.nc") as source:
        observations = (
            source[["tas"]]
            .sel(time=slice("2000", "2002"), lat=[50.75], lon=[9.25])
            .load()
        )
    with xr.open_dataset("tests/data/20CRv3-ERA5_germany_ssa_gmt.nc") as source:
        gmt = source[["tas"]].sel(time=slice("2000", "2002")).load()

    config = Config(
        gmt_file=tmp_path / "gmt-fit.nc",
        input_file=tmp_path / "obs-fit.nc",
        variable="tas",
        output_dir=tmp_path / "fit",
        solver=solver,
        modes=1,
        start_date="2000-01-01",
        stop_date="2001-12-31",
        gmt_calibration_start="2000-01-01",
        gmt_calibration_stop="2001-12-31",
        legacy_full_period_scaling=True,
    )
    observations.sel(time=slice(None, config.stop_date)).to_netcdf(config.input_file)
    gmt.sel(time=slice(None, config.stop_date)).to_netcdf(config.gmt_file)
    config_file = tmp_path / "fit.toml"
    config_file.write_text(config.to_toml())
    command = [
        sys.executable,
        "-m",
        "attrici",
        "detrend",
        "--solver",
        solver,
        "--logp-threshold=-inf",
        "--report-variables",
        "y",
        "cfact",
    ]
    subprocess.run(
        [*command, "--config", str(config_file), "--write-trace"],
        check=True,
    )
    timeseries = Path("timeseries/tas/lat_50.75/ts_lat50.75_lon9.25.nc")
    original = xr.load_dataset(config.output_dir / timeseries)
    assert not np.array_equal(original.cfact.values, original.y.values)

    # Change the application range while keeping calibration data and GMT unchanged.
    extended = observations.copy(deep=True)
    extended["tas"] = extended.tas.where(
        extended.time <= np.datetime64(config.stop_date), extended.tas + 20
    )
    assert (
        extended.tas.max()
        > observations.sel(time=slice(None, config.stop_date)).tas.max()
    )
    extended.to_netcdf(tmp_path / "obs-extended.nc")
    gmt.to_netcdf(tmp_path / "gmt-extended.nc")
    replay = replace(
        config,
        gmt_file=tmp_path / "gmt-extended.nc",
        input_file=tmp_path / "obs-extended.nc",
        output_dir=tmp_path / "replay",
        trace_file=config.output_dir / "trace/tas/lat_50.75/trace_lat50.75_lon9.25.nc",
    )
    config_file = tmp_path / "replay.toml"
    config_file.write_text(replay.to_toml())
    subprocess.run(
        [*command, "--config", str(config_file)],
        check=True,
    )
    actual = xr.load_dataset(replay.output_dir / timeseries)
    np.testing.assert_allclose(
        actual.cfact.sel(time=original.time), original.cfact, rtol=0, atol=1e-5
    )
