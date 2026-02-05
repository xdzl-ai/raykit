import sys
import os
import json
import tempfile
import pytest
from unittest.mock import patch, MagicMock
from raykit.app import RayKit
from raykit import s3_loader, hyperparams

def test_raykit_helper(monkeypatch):
    # 创建临时的超参数 JSON 文件
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".json") as tmp:
        json.dump({"epochs": 10, "lr": 0.001}, tmp)
        hyperparam_path = tmp.name

    # 构造 CLI 参数
    test_args = [
        "prog",
        "--s3-endpoint=http://minio:9000",
        "--s3-access-key=abc",
        "--s3-secret-key=xyz",
        "--dataset-path=fake-bucket/data",
        "--model-path=/tmp/model",                   # 必须补充
        "--num-workers=2",                           # 必须补充
        "--hyperparam-path=" + hyperparam_path,
        "--callback-url=http://localhost/callback",
        "--submission-id=test-job",
        "--workspace-id=ws-0001"
    ]
    monkeypatch.setattr(sys, 'argv', test_args)

    # mock dataset 加载
    monkeypatch.setattr(s3_loader, "load_dataset", lambda *args, **kwargs: "mocked-dataset")
    # mock 超参数加载
    monkeypatch.setattr(hyperparams, "load_hyperparams", lambda path: {"epochs": 10, "lr": 0.001})

    # 构造 RayKit 实例
    raykit = RayKit()

    # 断言：验证懒加载方法是否按预期工作
    assert raykit.get_params()["epochs"] == 10
    assert raykit.get_callback().submission_id == "test-job"

    # 清理临时文件
    os.remove(hyperparam_path)

@pytest.fixture
def mock_cli_config():
    mock_config = MagicMock()
    mock_config.s3_config = MagicMock()
    mock_config.dataset_path = "mock-path"
    mock_config.hyperparam_path = "mock-hyper.json"
    mock_config.callback_url = "http://localhost/callback"
    mock_config.submission_id = "sub-001"
    mock_config.workspace_id = "ws-001"
    return mock_config


@patch("raykit.app.CallbackConfig")
@patch("raykit.app.get_s3_filesystem")
@patch("raykit.app.parse_args")
def test_raykit_init(mock_parse_args, mock_get_fs, mock_callback, mock_cli_config):
    mock_parse_args.return_value = mock_cli_config
    mock_get_fs.return_value = "mock-fs"
    mock_callback.return_value = "mock-callback"

    rk = RayKit()

    assert rk.config == mock_cli_config
    assert rk.fs == "mock-fs"
    assert rk.callback == "mock-callback"
    assert rk.dataset is None
    assert rk.params is None


@patch("raykit.app.load_dataset")
@patch("raykit.app.get_s3_filesystem")
@patch("raykit.app.parse_args")
def test_get_dataset_lazy(mock_parse_args, mock_get_fs, mock_load_dataset, mock_cli_config):
    mock_parse_args.return_value = mock_cli_config
    mock_get_fs.return_value = "mock-fs"
    mock_load_dataset.return_value = "mock-dataset"

    rk = RayKit()

    result = rk.get_dataset(data_type="image", use_huggingface=False)

    mock_load_dataset.assert_called_once_with(
        "mock-path", mock_cli_config.s3_config, data_type="image", use_huggingface=False
    )
    assert result == "mock-dataset"
    assert rk.dataset == "mock-dataset"  # 确保缓存生效


@patch("raykit.app.load_hyperparams")
@patch("raykit.app.get_s3_filesystem")
@patch("raykit.app.parse_args")
def test_get_params_lazy(mock_parse_args, mock_get_fs, mock_load_hyperparams, mock_cli_config):
    mock_parse_args.return_value = mock_cli_config
    mock_get_fs.return_value = "mock-fs"
    mock_load_hyperparams.return_value = {"lr": 0.01}

    rk = RayKit()

    result = rk.get_params()

    mock_load_hyperparams.assert_called_once_with("mock-hyper.json")
    assert result == {"lr": 0.01}
    assert rk.params == {"lr": 0.01}


@patch("raykit.app.CallbackConfig")
@patch("raykit.app.get_s3_filesystem")
@patch("raykit.app.parse_args")
def test_get_callback(mock_parse_args, mock_get_fs, mock_callback, mock_cli_config):
    mock_parse_args.return_value = mock_cli_config
    mock_get_fs.return_value = "mock-fs"
    mock_callback.return_value = "mock-callback"

    rk = RayKit()
    result = rk.get_callback()

    assert result == "mock-callback"
    mock_callback.assert_called_once_with(
        url="http://localhost/callback",
        submission_id="sub-001",
        workspace_id="ws-001"
    )