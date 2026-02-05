# raykit/config.py

import argparse
from dataclasses import dataclass
from typing import List


@dataclass
class S3Config:
    endpoint: str
    access_key: str
    secret_key: str

    def to_hf_storage_options(self):
        return {
            "key": self.access_key,
            "secret": self.secret_key,
            "client_kwargs": {"endpoint_url": "http://" + self.endpoint},
        }


@dataclass
class CLIConfig:
    s3_config: S3Config
    dataset_path: str
    annotation_path: str
    model_path: str
    architecture_path: str
    num_workers: int
    split_ratio: List[float]
    hyperparam_path: str
    callback_url: str
    submission_id: str
    workspace_id: str
    use_gpu: bool


def parse_args() -> CLIConfig:
    parser = argparse.ArgumentParser(description="RayKit Training Preparation")
    parser.add_argument("--s3-endpoint", required=True, help="S3 endpoint URL (e.g. s3.example.com)")
    parser.add_argument("--s3-access-key", required=True, help="S3 access key")
    parser.add_argument("--s3-secret-key", required=True, help="S3 secret key")
    parser.add_argument("--dataset-path", required=True, help="Path to the dataset")
    parser.add_argument("--annotation-path", help="Path to the annotation file (optional)")
    parser.add_argument("--model-path", required=True, help="Path to save or load the model")
    parser.add_argument("--architecture-path", type=str)
    parser.add_argument("--split-ratio", type=float, nargs='+', default=[0.8, 0.1, 0.1], help="Train/val/test split ratios")
    parser.add_argument("--num-workers", type=int, default=1, help="Number of workers for data loading")
    parser.add_argument("--hyperparam-path", default="hyper_parameters.json", help="Path to hyperparameter JSON")
    parser.add_argument("--callback-url", required=True, help="Callback URL after completion")
    parser.add_argument("--submission-id", required=True, help="Submission ID")
    parser.add_argument("--workspace-id", required=True, help="Workspace ID")
    parser.add_argument("--use-gpu", action="store_true", help="Flag to enable GPU usage")

    args = parser.parse_args()

    s3_cfg = S3Config(
        endpoint=args.s3_endpoint,
        access_key=args.s3_access_key,
        secret_key=args.s3_secret_key
    )

    cli_cfg = CLIConfig(
        s3_config=s3_cfg,
        dataset_path=args.dataset_path,
        model_path=args.model_path,
        architecture_path=args.architecture_path,
        annotation_path=args.annotation_path,
        split_ratio=args.split_ratio,
        num_workers=args.num_workers,
        hyperparam_path=args.hyperparam_path,
        callback_url=args.callback_url,
        submission_id=args.submission_id,
        workspace_id=args.workspace_id,
        use_gpu=args.use_gpu,
    )

    return cli_cfg
