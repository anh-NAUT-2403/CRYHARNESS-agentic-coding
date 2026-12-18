"""Generated Unit Tests for Case 3: I/O with Mocking."""

from unittest.mock import MagicMock, mock_open, patch
import pytest
from eval_cases.case3_io_mock.file_backup_service import (
    backup_configuration_file,
    load_remote_api_token,
)


@patch("os.path.exists")
@patch("os.path.isdir")
@patch("os.makedirs")
@patch("shutil.copy2")
@patch("os.path.getsize")
@patch("builtins.open", new_callable=mock_open)
def test_backup_configuration_file_success(mock_file, mock_getsize, mock_copy, mock_makedirs, mock_isdir, mock_exists):
    mock_exists.return_value = True
    mock_isdir.return_value = False
    mock_getsize.return_value = 1024

    result = backup_configuration_file("/etc/app/config.json", "/var/backups")

    assert result["status"] == "SUCCESS"
    assert result["size_bytes"] == 1024
    assert result["source"] == "/etc/app/config.json"
    mock_makedirs.assert_called_once_with("/var/backups", exist_ok=True)
    mock_copy.assert_called_once()
    mock_file.assert_called_once()


@patch("os.path.exists")
def test_backup_configuration_file_not_found(mock_exists):
    mock_exists.return_value = False
    with pytest.raises(FileNotFoundError, match="không tồn tại"):
        backup_configuration_file("/missing/config.yaml", "/var/backups")


@patch("os.path.exists")
@patch("builtins.open", new_callable=mock_open, read_data="SECRET_API_KEY_12345")
def test_load_remote_api_token_existing_file(mock_file, mock_exists):
    mock_exists.return_value = True
    token = load_remote_api_token("/secrets/token.txt")
    assert token == "SECRET_API_KEY_12345"


@patch("os.path.exists")
def test_load_remote_api_token_missing_file_default(mock_exists):
    mock_exists.return_value = False
    token = load_remote_api_token("/missing/token.txt", default_token="FALLBACK")
    assert token == "FALLBACK"
