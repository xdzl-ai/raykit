# raykit/callbacks.py
from dataclasses import dataclass


@dataclass
class CallbackConfig:
    url: str
    submission_id: str
    workspace_id: str

    def as_dict(self):
        return {
            "url": self.url,
            "submission_id": self.submission_id,
            "workspace_id": self.workspace_id,
        }