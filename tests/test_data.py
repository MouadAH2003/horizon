import pandas as pd
import pytest

from horizon import data


def test_bundled_msft_is_regular_business_days():
    s = data.load_dataset("msft")
    assert s.name == "MSFT"
    assert s.start == pd.Timestamp("2017-01-03")
    assert s.end == pd.Timestamp("2022-08-31")
    assert pd.infer_freq(s.values.index) == "B"
    assert not s.values.isna().any()


def test_load_csv_regularises_and_registers(tmp_path):
    path = tmp_path / "sales.csv"
    dates = pd.bdate_range("2023-01-02", periods=40)
    frame = pd.DataFrame({"when": dates.delete([5, 6]), "units": range(38)})  # two gaps
    frame.sample(frac=1, random_state=0).to_csv(path, index=False)  # unsorted on disk
    s = data.load_csv(path, "when", "units", name="sales")
    assert len(s) == 40
    assert s.values.iloc[5] == s.values.iloc[4]  # forward-filled
    data.register(s)
    assert "SALES" in data.list_datasets()
    assert data.load_dataset("Sales") is s


def test_load_csv_that_starts_on_a_weekend(tmp_path):
    path = tmp_path / "daily.csv"
    dates = pd.date_range("2023-01-07", periods=60).delete(2)  # Saturday, and no Monday
    pd.DataFrame({"Date": dates, "Close": range(59)}).to_csv(path, index=False)
    s = data.load_csv(path)
    assert s.start == pd.Timestamp("2023-01-09")
    assert s.values.iloc[0] == 1  # Sunday's value


def test_load_csv_missing_column(tmp_path):
    path = tmp_path / "x.csv"
    pd.DataFrame({"a": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="no column"):
        data.load_csv(path, "Date", "Close")


def test_unknown_dataset():
    with pytest.raises(KeyError, match="Available"):
        data.load_dataset("nope")


def test_long_format():
    long = data.load_dataset("SYNTH").to_long()
    assert list(long.columns) == ["unique_id", "ds", "y"]
