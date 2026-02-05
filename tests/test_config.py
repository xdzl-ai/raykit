import sys
import pytest
from raykit.config import parse_args

def test_parse_args(monkeypatch):
    test_args = [
        "prog",
        "--s3-endpoint=minio:9000",
        "--s3-access-key=abc",
        "--s3-secret-key=xyz",
        "--dataset-path=test-ds",
        "--model-path=model-dir",
        "--callback-url=http://localhost/callback",
        "--submission-id=job-123",
        "--workspace-id=ws-001",
        "--use-gpu"
    ]
    monkeypatch.setattr(sys, 'argv', test_args)
    config = parse_args()

    assert config.s3_config.endpoint == "minio:9000"
    assert config.s3_config.access_key == "abc"
    assert config.s3_config.secret_key == "xyz"
    assert config.dataset_path == "test-ds"
    assert config.model_path == "model-dir"
    assert config.callback_url == "http://localhost/callback"
    assert config.submission_id == "job-123"
    assert config.workspace_id == "ws-001"
    assert config.split_ratio == [0.8, 0.1, 0.1]  # default
    assert config.num_workers == 1  # default
    assert config.hyperparam_path == "hyper_parameters.json"  # default
    assert config.use_gpu is True
