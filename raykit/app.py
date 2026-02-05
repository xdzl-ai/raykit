# raykit/app.py
from .config import parse_args
from .s3_loader import get_s3_filesystem, load_dataset
from .hyperparams import load_hyperparams
from .callbacks import CallbackConfig
from .model_store import download_model, upload_model


class RayKit:
    def __init__(self):
        self.config = parse_args()
        self.fs = get_s3_filesystem(self.config.s3_config)
        self.dataset = None  # 懒加载
        self.hyp = None
        self.callback = None

    def get_dataset(self, data_type: str = "image", use_huggingface: bool = False):
        if self.dataset is None:
            self.dataset = load_dataset(
                self.config.dataset_path,
                self.config.s3_config,
                data_type=data_type,
                use_huggingface=use_huggingface,
            )
        return self.dataset

    def get_hyperparams(self, verbose: bool = True):
        if self.hyp is None:
            self.hyp = load_hyperparams(self.config.hyperparam_path, verbose=verbose)
        return self.hyp

    def get_callback(self):
        if self.callback is None:
            self.callback = CallbackConfig(
                url=self.config.callback_url,
                submission_id=self.config.submission_id,
                workspace_id=self.config.workspace_id,
            )
        return self.callback

    def upload_model(self, local_path: str, s3_subpath: str = None):
        """
        param local_path: 本地模型路径
        param s3_subpath: 上传到 S3 的子路径
        例如：
        训练完后，模型保存在 /tmp/model.pt，上传后文件名为model.pt
        调用： upload_model('/tmp/model.pt', 'model.pt')
        """
        s3_base_path = f"{self.config.workspace_id}/job/{self.config.submission_id}"
        return upload_model(self.fs, local_path, s3_base_path, s3_subpath)

    def download_model(self, local_path: str = None):
        """
        下载模型文件，支持 zip 自动解压。若 local_dir 未提供，则使用临时目录。

        Returns:
            str: 下载并准备好的模型本地目录
        """
        return download_model(self.fs, self.config.model_path, local_path)