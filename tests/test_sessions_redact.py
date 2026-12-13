import io
import logging

from lss.sessions.redact import RedactingFilter, Redactor, redact_text
from sessions_fixtures import OTHER_SECRET, TT_SESSION, X_AUTH, X_CT0


def test_patterns():
    text = (
        f"Cookie: auth_token={X_AUTH}; ct0={X_CT0}\n"
        f"set-cookie: sessionid={TT_SESSION}; Path=/\n"
        f"url ?sessionid={TT_SESSION}&x=1 and ct0={X_CT0}, done\n"
        "jwt eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ4In0.c2lnbmF0dXJl end"
    )
    out = redact_text(text)
    for secret in (X_AUTH, X_CT0, TT_SESSION, "c2lnbmF0dXJl"):
        assert secret not in out
    assert "Cookie: [redacted]" in out
    assert "ct0=[redacted]" in out
    assert "done" in out and "end" in out


def test_registered_values():
    r = Redactor()
    r.add(OTHER_SECRET)
    r.add("ab")  # too short to register safely; ignored
    assert OTHER_SECRET not in r.redact(f"value {OTHER_SECRET} here")
    assert "ab" in r.redact("ab")


def test_logging_filter_covers_args_and_exceptions():
    buf = io.StringIO()
    log = logging.getLogger("lss-test-redact")
    log.handlers.clear()
    h = logging.StreamHandler(buf)
    h.setFormatter(logging.Formatter("%(message)s"))
    r = Redactor()
    r.add(OTHER_SECRET)
    h.addFilter(RedactingFilter(r))
    log.addHandler(h)
    log.propagate = False
    log.warning("header %s", f"Cookie: auth_token={X_AUTH}")
    log.warning("raw %s", OTHER_SECRET)
    try:
        raise RuntimeError(f"failed with sessionid={TT_SESSION}")
    except RuntimeError:
        log.exception("boom")
    out = buf.getvalue()
    for secret in (X_AUTH, OTHER_SECRET, TT_SESSION):
        assert secret not in out
    assert "boom" in out and "RuntimeError" in out
