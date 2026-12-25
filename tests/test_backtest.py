import json

import numpy as np
import pytest

from horizon import data
from horizon.backtest import backtest, cutoffs


def test_cutoffs_are_expanding_and_leave_room():
    cuts = cutoffs(200, h=5, n_windows=4, step=5)
    assert cuts == [180, 185, 190, 195]
    with pytest.raises(ValueError, match="Not enough history"):
        cutoffs(80, h=10, n_windows=5, step=10)


def test_backtest_never_sees_the_future():
    s = data.load_dataset("SYNTH")
    result = backtest(s, ["drift"], h=5, n_windows=3)
    fc = result.forecasts
    assert (fc["ds"] > fc["cutoff"]).all()
    assert set(fc["model"]) == {"naive", "drift"}  # naive added as the benchmark
    assert len(fc) == 2 * 3 * 5


def test_models_only_get_data_up_to_the_cutoff(monkeypatch):
    from horizon import models

    s = data.load_dataset("SYNTH")
    seen = []

    class Spy(models.Forecaster):
        def predict(self, series, h, levels=(80,)):
            seen.append(series.values)
            return models.get_model("naive").predict(series, h, levels)

    monkeypatch.setitem(models.MODELS, "spy", models.ModelSpec("spy", "test", "records its input", Spy))
    fc = backtest(s, ["spy"], h=5, n_windows=3).forecasts.query("model == 'spy'")

    assert [len(v) for v in seen] == [len(s) - 15, len(s) - 10, len(s) - 5]
    for values, (cutoff, window) in zip(seen, fc.groupby("cutoff"), strict=True):
        assert values.index[-1] == cutoff
        np.testing.assert_array_equal(window["y"], s.values.loc[window["ds"]])


def test_result_is_valid_json():
    """The naive forecast is flat, so it has no direction score."""
    payload = backtest(data.load_dataset("SYNTH"), ["naive"], h=5, n_windows=2).to_dict()
    assert payload["leaderboard"][0]["direction_%"] is None
    json.dumps(payload, allow_nan=False)


def test_models_beat_naive_on_structured_series():
    result = backtest(data.load_dataset("SYNTH"), ["auto_ets", "seasonal_naive"], h=5, n_windows=4)
    board = result.leaderboard.set_index("model")
    assert board.loc["naive", "skill_vs_naive_%"] == 0
    assert board.loc["auto_ets", "skill_vs_naive_%"] > 50
    assert result.best_model != "naive"
    payload = result.to_dict()
    assert payload["leaderboard"][0]["rank"] == 1


def test_failing_model_is_reported_not_fatal(monkeypatch):
    from horizon import models

    class Broken(models.Forecaster):
        def predict(self, series, h, levels=(80,)):
            raise RuntimeError("boom")

    monkeypatch.setitem(models.MODELS, "broken", models.ModelSpec("broken", "test", "always fails", Broken))
    result = backtest(data.load_dataset("SYNTH"), ["broken"], h=5, n_windows=2)
    assert "broken" in result.errors
    assert list(result.leaderboard["model"]) == ["naive"]
