import pytest


@pytest.fixture(autouse=True)
def _normal_scene_sampling(monkeypatch):
    """Test jobs have few or no comments, which would switch the scene stage to dense sampling (script v4). Tests
    of that behaviour unset this."""
    monkeypatch.setenv("LSS_COMMENT_THRESHOLD", "0")
