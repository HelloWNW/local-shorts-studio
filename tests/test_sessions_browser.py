from pathlib import Path

from lss.sessions.browser import FORBIDDEN_FLAGS, BrowserConfig, chromium_args, xvnc_args


def test_chromium_flags_keep_sandbox_and_force_proxy():
    args = chromium_args(BrowserConfig(proxy="http://egress-proxy:3128"), Path("/run/lss/browser/p1"))
    joined = " ".join(args)
    for bad in FORBIDDEN_FLAGS:
        assert not any(a == bad or a.startswith(bad + "=") for a in args), bad
    assert "--no-sandbox" not in joined
    assert "--remote-debugging-pipe" in args
    assert not any(a.startswith("--remote-debugging-port") for a in args)
    assert "--proxy-server=http://egress-proxy:3128" in args
    assert "--proxy-bypass-list=<-loopback>" in args
    assert "--user-data-dir=/run/lss/browser/p1" in args
    assert "--force-webrtc-ip-handling-policy=disable_non_proxied_udp" in args


def test_xvnc_is_loopback_only_and_has_no_tcp_x11():
    args = xvnc_args(BrowserConfig())
    assert "-localhost" in args
    assert args[args.index("-interface") + 1] == "127.0.0.1"
    assert args[args.index("-rfbport") + 1] == "5901"
    assert "-nolisten" in args and args[args.index("-nolisten") + 1] == "tcp"
