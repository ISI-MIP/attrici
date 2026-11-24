from pathlib import Path

import netCDF4  # noqa Used to suppress warning https://github.com/pydata/xarray/issues/7259
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from attrici.detrend import Config, detrend


def detrend_run(variable_name, tmp_path):
    config = Config(
        gmt_file=Path("./tests/data/20CRv3-ERA5_germany_ssa_gmt.nc"),
        input_file=Path("./tests/data/20CRv3-ERA5_germany_obs.nc"),
        mask_file=Path("./tests/data/mask_lat50.75_lon9.25.nc"),
        variable=variable_name,
        output_dir=tmp_path,
        legacy_v1_1=True,
        legacy_full_period_scaling=True,
        overwrite=True,
        report_variables=["y", "cfact"],
        solver="scipy",
        stop_date="2021-12-31",
        modes=4,
    )
    detrend(config)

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


rtol = 1e-03


@pytest.mark.slow
def test_detrend_run_tas(tmp_path):
    actual, desired = detrend_run("tas", tmp_path)
    np.testing.assert_allclose(actual.cfact, desired.cfact, rtol=1e-05, atol=1e-05)
    np.testing.assert_allclose(actual.y, desired.y)


@pytest.mark.slow
def test_detrend_run_tasskew(tmp_path):
    actual, desired = detrend_run("tasskew", tmp_path)
    np.testing.assert_allclose(actual.cfact, desired.cfact, rtol=rtol, atol=1e-05)
    np.testing.assert_allclose(actual.y, desired.y)


@pytest.mark.slow
def test_detrend_run_tasrange(tmp_path):
    actual, desired = detrend_run("tasrange", tmp_path)
    np.testing.assert_allclose(actual.cfact, desired.cfact, rtol=rtol, atol=0.003)
    np.testing.assert_allclose(actual.y, desired.y)


@pytest.mark.slow
def test_detrend_run_pr(tmp_path):
    actual, desired = detrend_run("pr", tmp_path)

    # Days with rain in both
    data = pd.DataFrame(
        {"actual": actual.cfact.values, "desired": desired.cfact.values}
    )
    test_data = data[(data.actual > 0) & (data.desired > 0)]
    np.testing.assert_allclose(
        test_data.actual, test_data.desired, rtol=rtol, atol=5e-05
    )

    # Days with rain in one dataset should have no or little rain in the other
    test_data = data[(data.actual <= 0) | (data.desired <= 0)]
    np.testing.assert_allclose(
        test_data.actual, test_data.desired, rtol=rtol, atol=1e-05
    )

    np.testing.assert_allclose(actual.y, desired.y)


@pytest.mark.slow
def test_detrend_run_ps(tmp_path):
    actual, desired = detrend_run("ps", tmp_path)
    np.testing.assert_allclose(actual.cfact, desired.cfact, rtol=1e-05, atol=1e-05)
    np.testing.assert_allclose(actual.y, desired.y)


@pytest.mark.slow
def test_detrend_run_hurs(tmp_path):
    actual, desired = detrend_run("hurs", tmp_path)
    np.testing.assert_allclose(actual.cfact, desired.cfact, rtol=rtol, atol=0.01)
    np.testing.assert_allclose(actual.y, desired.y)


@pytest.mark.slow
def test_detrend_run_rsds(tmp_path):
    actual, desired = detrend_run("rsds", tmp_path)
    np.testing.assert_allclose(actual.cfact, desired.cfact, rtol=rtol, atol=0.06)
    np.testing.assert_allclose(actual.y, desired.y)


@pytest.mark.slow
def test_detrend_run_rlds(tmp_path):
    actual, desired = detrend_run("rlds", tmp_path)
    np.testing.assert_allclose(actual.cfact, desired.cfact, rtol=rtol, atol=1e-05)
    np.testing.assert_allclose(actual.y, desired.y)


@pytest.mark.slow
def test_detrend_run_sfc_wind(tmp_path):
    actual, desired = detrend_run("sfcWind", tmp_path)
    np.testing.assert_allclose(actual.cfact, desired.cfact, rtol=rtol, atol=0.001)
    np.testing.assert_allclose(actual.y, desired.y)
