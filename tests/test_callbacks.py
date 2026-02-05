from raykit.callbacks import CallbackConfig

def test_callback_config():
    cb = CallbackConfig(
        url="http://localhost/callback",
        submission_id="sub-456",
        workspace_id="ws-789"
    )
    assert cb.as_dict()["submission_id"] == "sub-456"
