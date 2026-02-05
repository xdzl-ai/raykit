import pytest
from unittest.mock import patch, MagicMock

from raykit.s3_loader import get_s3_filesystem, load_dataset
from raykit.config import S3Config


def test_get_s3_filesystem_invalid_credentials():
    s3_config = S3Config(
        endpoint="http://minio:9000",
        access_key="fake",
        secret_key="fake",
    )
    fs = get_s3_filesystem(s3_config)
    assert fs is not None  # 建立对象不抛错，但读取时才会失败


@pytest.fixture
def mock_s3_config():
    return S3Config(
        endpoint="minio:9000",
        access_key="abc",
        secret_key="xyz"
    )


@patch("raykit.s3_loader.get_s3_filesystem")
@patch("raykit.s3_loader.ray.data.read_images")
def test_load_dataset_image(mock_read_images, mock_get_fs, mock_s3_config):
    mock_fs = MagicMock()
    mock_get_fs.return_value = mock_fs

    load_dataset("bucket/images", mock_s3_config, data_type="image")

    mock_read_images.assert_called_once_with(
        "s3://bucket/images",
        filesystem=mock_fs,
        include_paths=True
    )


@patch("raykit.s3_loader.get_s3_filesystem")
@patch("raykit.s3_loader.ray.data.read_json")
def test_load_dataset_json(mock_read_json, mock_get_fs, mock_s3_config):
    mock_fs = MagicMock()
    mock_get_fs.return_value = mock_fs

    load_dataset("bucket/json", mock_s3_config, data_type="json")

    mock_read_json.assert_called_once_with(
        "s3://bucket/json",
        filesystem=mock_fs
    )


@patch("raykit.s3_loader.get_s3_filesystem")
@patch("raykit.s3_loader.ray.data.read_binary_files")
def test_load_dataset_binary(mock_read_binary, mock_get_fs, mock_s3_config):
    mock_fs = MagicMock()
    mock_get_fs.return_value = mock_fs

    load_dataset("bucket/binary", mock_s3_config, data_type="binary")

    mock_read_binary.assert_called_once_with(
        ["s3://bucket/binary"],
        filesystem=mock_fs
    )


@patch("raykit.s3_loader.get_s3_filesystem")
@patch("raykit.s3_loader.ray.data.read_text")
def test_load_dataset_text(mock_read_text, mock_get_fs, mock_s3_config):
    mock_fs = MagicMock()
    mock_get_fs.return_value = mock_fs

    load_dataset("bucket/text", mock_s3_config, data_type="text")

    mock_read_text.assert_called_once_with(
        "s3://bucket/text",
        filesystem=mock_fs
    )


@patch("raykit.s3_loader.datasets.load_dataset")
def test_load_dataset_hf_json(mock_load_dataset, mock_s3_config):
    load_dataset(
        "bucket/hf-json", mock_s3_config, data_type="json", use_huggingface=True
    )

    mock_load_dataset.assert_called_once_with(
        "json",
        data_files="s3://bucket/hf-json",
        storage_options=mock_s3_config.to_hf_storage_options(),
    )


def test_load_dataset_invalid_type(mock_s3_config):
    with pytest.raises(ValueError, match="Unsupported data type: csv"):
        load_dataset("bucket/unknown", mock_s3_config, data_type="csv")
