"""Tests for the CDC data loader."""

import pandas as pd
import pytest

from diabetes_care.exception import CustomException
from diabetes_care.risk.data import CDC_CSV_PATH, TARGET, download_cdc_data, load_cdc_data


def test_load_reads_csv(tmp_path):
    # tmp_path is a temporary folder pytest creates and deletes for us.
    path = tmp_path / "tiny.csv"
    pd.DataFrame({"BMI": [25, 32], TARGET: [0, 1]}).to_csv(path, index=False)

    df = load_cdc_data(path)

    assert df.shape == (2, 2)
    assert list(df[TARGET]) == [0, 1]


def test_load_missing_file_raises_custom_exception(tmp_path):
    with pytest.raises(CustomException):
        load_cdc_data(tmp_path / "does_not_exist.csv")


def test_download_skips_when_file_exists(tmp_path):
    path = tmp_path / "already_here.csv"
    path.write_text("x\n1\n")

    download_cdc_data(path)  # must not download or overwrite

    assert path.read_text() == "x\n1\n"


@pytest.mark.skipif(not CDC_CSV_PATH.exists(), reason="real data not downloaded")
def test_real_data_shape_and_target():
    df = load_cdc_data()

    assert df.shape == (253_680, 22)
    assert set(df[TARGET].unique()) == {0, 1}
    assert df.isna().sum().sum() == 0
