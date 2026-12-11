"""Checks that the project's basic building blocks work."""

import sys

import pytest

from diabetes_care.config import DATA_DIR, PROJECT_ROOT
from diabetes_care.exception import CustomException


def test_project_root_is_correct():
    # The root folder is the one that contains CLAUDE.md.
    assert (PROJECT_ROOT / "CLAUDE.md").exists()


def test_data_dir_is_inside_project_on_laptop():
    assert DATA_DIR == PROJECT_ROOT / "data"


def test_custom_exception_reports_file_and_line():
    with pytest.raises(CustomException) as info:
        try:
            1 / 0
        except Exception as e:
            raise CustomException(e, sys) from e

    message = str(info.value)
    assert "test_setup.py" in message
    assert "division by zero" in message
