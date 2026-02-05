import os
import tempfile
import uuid
import zipfile
import shutil
import pyarrow.fs


def upload_model(
    s3_fs: pyarrow.fs.FileSystem,
    local_path: str,
    s3_base_path: str,
    s3_subpath: str = None
) -> str:
    """
    上传模型。如果是文件夹则自动压缩 zip 并上传，返回 S3 中的文件名。

    Args:
        s3_fs: S3 文件系统对象
        local_path: 本地模型路径（文件或目录）
        s3_base_path: S3 上传基础路径（如 job/12345/）
        s3_subpath: S3中保存文件的相对路径（可选）

    Returns:
        str: 实际上传到 S3 的文件名（用于记录或回传）
    """
    if os.path.isdir(local_path):
        # 压缩为 zip，生成唯一文件名
        filename = f"model_{uuid.uuid4().hex[:8]}.zip"
        print(f"正在压缩模型文件夹: {local_path} 到 {filename}")
        zip_path = compress_folder_to_zip(local_path)
        final_s3_path = os.path.join(s3_base_path, s3_subpath or filename)
        print(f"正在上传模型压缩包到S3: {final_s3_path}")
        _upload_file(s3_fs, zip_path, final_s3_path)
        os.remove(zip_path)
        return filename

    elif os.path.isfile(local_path):
        # 使用本地文件名或用户指定的 s3_subpath
        filename = s3_subpath or os.path.basename(local_path)
        final_s3_path = os.path.join(s3_base_path, filename)
        print(f"正在上传模型文件到S3: {final_s3_path}")
        _upload_file(s3_fs, local_path, final_s3_path)
        return filename

    else:
        raise ValueError(f"{local_path} 是无效路径")


def download_model(s3_fs: pyarrow.fs.FileSystem, s3_path: str, local_dir: str = None) -> str:
    """
    下载模型文件，支持 zip 自动解压。若 local_dir 未提供，则使用临时目录。

    Returns:
        str: 下载并准备好的模型本地目录
    """
    if local_dir is None:
        local_dir = tempfile.mkdtemp(prefix="raykit_model_")
    print(f"正在下载模型到临时目录: {local_dir}")
    os.makedirs(local_dir, exist_ok=True)
    filename = os.path.basename(s3_path)
    local_temp_path = os.path.join(local_dir, filename)

    # 下载文件
    with s3_fs.open_input_file(s3_path) as s3_file, open(local_temp_path, "wb") as f:
        shutil.copyfileobj(s3_file, f)

    # 如果是 zip，解压
    if zipfile.is_zipfile(local_temp_path):
        with zipfile.ZipFile(local_temp_path, "r") as zip_ref:
            zip_ref.extractall(local_dir)
        os.remove(local_temp_path)
        print(f"✅ ZIP模型已解压到: {local_dir}")
    else:
        print(f"✅ 模型文件已下载: {local_temp_path}")
        local_dir = os.path.dirname(local_temp_path)

    return local_dir


def compress_folder_to_zip(folder_path: str, output_path: str = "/tmp/model_upload.zip") -> str:
    if os.path.exists(output_path):
        os.remove(output_path)
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(folder_path):
            for file in files:
                full_path = os.path.join(root, file)
                arcname = os.path.relpath(full_path, folder_path)
                zipf.write(full_path, arcname=arcname)
    return output_path


def _upload_file(s3_fs: pyarrow.fs.FileSystem, local_file_path: str, s3_path: str):
    with open(local_file_path, "rb") as f:
        with s3_fs.open_output_stream(s3_path) as s3_file:
            shutil.copyfileobj(f, s3_file)
    print(f"✅ 已上传 {local_file_path} 到 S3: {s3_path}")
