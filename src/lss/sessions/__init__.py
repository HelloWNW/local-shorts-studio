"""Platform login sessions: encrypted store, cookie extraction, remote-browser login (#26).

Security design: docs/security/session-login.md. This package must stay importable without pydantic/yaml,
because the session-login image ships only `lss/__init__.py` and `lss/sessions/`. The controller (`web`)
needs aiohttp; crypto needs cryptography (`pip install 'lss[sessions]'`).
"""

from lss.sessions.platforms import PLATFORMS, Platform, get_platform
from lss.sessions.store import SessionLoad, load_for_consumer

__all__ = ["PLATFORMS", "Platform", "SessionLoad", "get_platform", "load_for_consumer"]
