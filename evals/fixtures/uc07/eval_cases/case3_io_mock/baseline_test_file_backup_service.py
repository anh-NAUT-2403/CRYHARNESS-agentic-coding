"""Baseline unit test for Case 3 (đo before_coverage thật sự)."""

from unittest.mock import patch
from eval_cases.case3_io_mock.file_backup_service import load_remote_api_token


@patch("os.path.exists", return_value=False)
def test_baseline_token_fallback(mock_exists):
    # Chỉ test nhánh fallback khi missing file
    token = load_remote_api_token("/missing/key.txt", default_token="DEFAULT")
    assert token == "DEFAULT"
