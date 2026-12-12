import pytest

from horizon import data
from horizon.forecast import forecast
from horizon.models import MODELS, available_models, chronos_installed, get_model

FAST = ["naive", "seasonal_naive", "drift", "auto_ets", "auto_theta", "lightgbm"]


@pytest.fixture(scope="module")
def synth():
    return data.load_dataset("SYNTH")


@pytest.mark.parametrize("name", FAST)
def test_forecast_shape_and_intervals(synth, name):
    fc = forecast(synth, name, h=7, levels=[80, 95])
    assert list(fc.columns) == ["ds", "mean", "lo-80", "hi-80", "lo-95", "hi-95"]
    assert len(fc) == 7
    assert fc["ds"].iloc[0] > synth.end
    assert (fc["lo-95"] <= fc["lo-80"] + 1e-9).all()
    assert (fc["lo-80"] <= fc["mean"] + 1e-9).all()
    assert (fc["mean"] <= fc["hi-80"] + 1e-9).all()
    assert fc.notna().all().all()


def test_naive_repeats_last_value(synth):
    fc = forecast(synth, "naive", h=3)
    assert (fc["mean"] == synth.values.iloc[-1]).all()


@pytest.mark.slow
def test_auto_arima_and_ensemble(synth):
    for name in ["auto_arima", "ensemble"]:
        assert len(forecast(synth.tail(300), name, h=5)) == 5


def test_registry_and_availability():
    names = {m["name"] for m in available_models()}
    assert names == set(MODELS)
    chronos = next(m for m in available_models() if m["name"] == "chronos")
    assert chronos["installed"] == chronos_installed()
    with pytest.raises(KeyError):
        get_model("prophet")


def test_horizon_bounds(synth):
    with pytest.raises(ValueError):
        forecast(synth, "naive", h=0)


@pytest.mark.skipif(not chronos_installed(), reason="foundation extra not installed")
def test_chronos(synth):  # pragma: no cover - needs torch and the Hugging Face Hub
    fc = forecast(synth, "chronos", h=5)
    assert len(fc) == 5
