import ray.data
import pyarrow.fs
import datasets
from .config import S3Config


def get_s3_filesystem(s3_config: S3Config):
    return pyarrow.fs.S3FileSystem(
        endpoint_override=s3_config.endpoint,
        access_key=s3_config.access_key,
        secret_key=s3_config.secret_key,
        scheme="http",
    )


def load_dataset(
    path: str,
    s3_config: S3Config,
    data_type: str = "image",
    use_huggingface: bool = False,
):
    """根据数据类型加载 Dataset。支持 image / json / binary"""
    
    full_path = "s3://" + path
    filesystem = get_s3_filesystem(s3_config)
    data_type = data_type.lower().strip()

    if use_huggingface and data_type == "json":
        return datasets.load_dataset(
            "json",
            data_files="s3://" + path,
            storage_options=s3_config.to_hf_storage_options(),
        )
    
    if data_type == "image":
        return ray.data.read_images(
            full_path, filesystem=filesystem, include_paths=True
        )

    elif data_type == "json":
        return ray.data.read_json(full_path, filesystem=filesystem)

    elif data_type == "binary":
        return ray.data.read_binary_files([full_path], filesystem=filesystem)

    elif data_type == "text":
        return ray.data.read_text(full_path, filesystem=filesystem)

    else:
        raise ValueError(f"Unsupported data type: {data_type}")
