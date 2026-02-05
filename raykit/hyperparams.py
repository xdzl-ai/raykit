from dataclasses import dataclass
import json
from typing import Any, Dict



@dataclass
class HyperParams:
    data: Dict[str, Any]

    def get(self, key: str, default=None) -> Any:
        return self.data.get(key, default)

    def as_dict(self) -> dict:
        return self.data


def load_hyperparams(path: str = "hyper_parameters.json", verbose: bool = True) -> HyperParams:
    """
    加载训练超参数，支持 JSON 和 YAML。
    优先级：指定路径 > 默认 hyper_parameters.json/yaml/yml
    """
    if path is None:
        for default_name in ["hyper_parameters.json", "hyper_parameters.yaml", "hyper_parameters.yml"]:
            if os.path.exists(default_name):
                path = default_name
                break
        else:
            raise FileNotFoundError("未提供超参数文件，且默认文件不存在")
    try:
        with open(path, "r") as f:
            data = json.load(f)
            hyp = HyperParams(data)
            if verbose:
                print("[RayKit] 加载超参数如下：")
                for k, v in hyp.data.items():
                    print(f"  {k}: {v}")
            return hyp
    except Exception as e:
        raise ValueError(f"读取超参数文件失败：{e}")
