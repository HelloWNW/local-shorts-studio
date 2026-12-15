"""tts service: a small HTTP API on lss-internal in front of Irodori-TTS-Server (Irodori-TTS v5). Stdlib only.

    POST /v1/audio/speech            OpenAI-compatible; returns audio. Header X-LSS-TTS-Device = device used.
    POST /v1/audio/speech/duration   predicted length of the same request, without synthesizing
    POST /unload                     stop the model and free its VRAM (it loads again on the next request)
    GET  /health                     {"status", "busy", "loaded", "device", "devices", "checkpoint", "models", ...}

    python -m lss.tts.service [--port 8093] [--config /config/config.yaml]
    python -m lss.tts.service download               model download into $HF_HOME (needs network)

Voices are described by captions, or by `irodori.reference`: the name of a clip that ships with this package (audio
the project synthesized itself), so that every line has the same voice. Reference audio or paths from a client, voice
uploads, continuation and LoRA paths of the upstream server are refused: the project does not clone real people's
voices. A line whose speech runs into the end of its length budget is generated again with a longer one.
Devices follow placement.tts with fallback, then CPU (lss.tts.engine). If LSS_TTS_API_KEY is set, POST requests need
`Authorization: Bearer <key>`.

A request with the header `X-LSS-Priority: preview` (the class editor's voice preview, sent by the orchestrator) is
served right after the request in progress and before the job lines that wait; the running one is never stopped.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from lss.asr.devices import candidates_for
from lss.config import DEFAULT_TTS_CHECKPOINT, TTS_BASE_CHECKPOINT, Config, TtsSettings, load_config
from lss.tts.audio import StretchError, ends_abruptly, stretch
from lss.tts.engine import Engine, EngineError

MAX_BODY = 64 * 1024
CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"
WATERMARK_REPO = "sony/silentcipher"
# Reviewed revisions (some files are pickles, so a moving `main` is not acceptable): repo -> (commit, files).
MODELS: dict[str, tuple[str, list[str] | None]] = {
    "Aratako/Irodori-TTS-v5-Small": (
        "4d96f8a7c51ae62c70b89ee34b735e521eb074c6",
        ["model.safetensors", "tokenizer/*"],
    ),
    CODEC_REPO: ("47376ee24834d7a05a48ebabfe3cde29b3c5e214", ["weights.pth"]),
    # Whole repo: its loader asks for all of it, and offline a partial snapshot fails (audio is then not watermarked).
    WATERMARK_REPO: ("a1c4d021905e0dc5b24be5f68db5fc4dba410ee1", None),
    "Aratako/Irodori-TTS-v5-Small-Quantized": (
        "7d55569c9b1c54fc2713a4cf93e8d7d21187b3f1",
        ["int8-weight-only/*", "tokenizer/*"],
    ),
}
REFERENCES = {p.stem: p for p in (Path(__file__).parent / "voices").glob("*.wav")}  # our own synthetic voices
LONGER_BUDGETS = (1.15, 1.3)  # duration_scale factors for a line whose speech was cut at the end
SPEECH_PATHS = ("/v1/audio/speech", "/v1/audio/speech/duration")
PRIORITY_HEADER = "X-LSS-Priority"
PRIORITY_PREVIEW = "preview"
TOP_FIELDS = {"model", "input", "voice", "response_format", "speed", "irodori"}
IRODORI_FIELDS = {
    "voice_caption",
    "reference",
    "style_caption",
    "seed",
    "num_steps",
    "seconds",
    "min_seconds",
    "max_seconds",
    "duration_scale",
    "cfg_scale_text",
    "cfg_scale_voice",
    "cfg_scale_style",
    "cfg_scale_tag",
    "cfg_guidance_mode",
    "trim_tail",
    "chunking_enabled",
    "chunk_min_chars",
}


class BadRequest(ValueError):
    pass


def _error(code: str, cls: str, message: str) -> dict:
    return {"error": {"code": code, "class": cls, "message": message}}


def clean_request(body) -> dict:
    """Keep the request to text + captions + sampling options; anything else is an error, not silently dropped."""
    if not isinstance(body, dict):
        raise BadRequest("body must be a JSON object")
    if unknown := set(body) - TOP_FIELDS:
        raise BadRequest(f"unsupported field(s): {', '.join(sorted(unknown))}")
    if not isinstance(body.get("input"), str) or not body["input"].strip():
        raise BadRequest("input must be a non-empty string")
    if body.get("voice") not in (None, "none"):
        raise BadRequest('voice must be "none": voices are described with irodori.voice_caption')
    opts = body.get("irodori") or {}
    if not isinstance(opts, dict):
        raise BadRequest("irodori must be a JSON object")
    if unknown := set(opts) - IRODORI_FIELDS:
        raise BadRequest(f"unsupported irodori option(s): {', '.join(sorted(unknown))}")
    if "reference" in opts:
        opts = dict(opts)
        name = opts.pop("reference")
        if not isinstance(name, str) or name not in REFERENCES:
            raise BadRequest(f"irodori.reference must be one of: {', '.join(sorted(REFERENCES))}")
        opts.pop("voice_caption", None)  # the model takes a caption or a reference, not both
        opts["ref_wav"] = str(REFERENCES[name])
    speed = body.get("speed", 1.0)
    if not isinstance(speed, int | float) or not 0.5 <= speed <= 4.0:
        raise BadRequest("speed must be a number from 0.5 to 4.0")
    if speed != 1.0 and body.get("response_format", "wav") != "wav":
        raise BadRequest("speed other than 1.0 needs response_format wav")
    return {**body, "model": "irodori-tts", "voice": "none", "irodori": opts}


class TtsService:
    def __init__(self, engine: Engine, *, api_key: str | None = None, hf_home: str | None = None):
        self.engine = engine
        self.api_key = api_key or None
        self.hf_home = Path(hf_home) if hf_home else None

    def authorized(self, header: str | None) -> bool:
        if self.api_key is None:
            return True
        return hmac.compare_digest((header or "").encode(), f"Bearer {self.api_key}".encode())

    def speech(self, path: str, body, *, urgent: bool = False) -> tuple[int, bytes, str, dict[str, str]]:
        try:
            req = clean_request(body)
        except BadRequest as e:
            return _json(400, _error("bad_request", "non_retryable_input", str(e)))
        # The model always speaks at its own pace; the rate is applied to its audio (lss.tts.audio).
        speed = float(req.pop("speed", 1.0))
        if speed != 1.0:
            req["response_format"] = "wav"
        try:
            r = self._generate(path, req, urgent=urgent)
        except EngineError as e:
            return _json(503, {**_error("tts_failed", "retryable_device", str(e)), "attempts": e.attempts})
        data = r.body
        if speed != 1.0 and r.status == 200:
            try:
                data = _at_speed(path, data, speed)
            except (StretchError, ValueError, KeyError, TypeError) as e:
                return _json(500, _error("speed_failed", "internal", str(e)))
        return r.status, data, r.content_type, {**r.headers, "X-LSS-TTS-Device": r.device}

    def _generate(self, path: str, req: dict, *, urgent: bool = False):
        """The child's answer. Speech that is still loud at the very end is generated again with a longer budget."""

        def send(body: dict):
            return self.engine.request(path, json.dumps(body, ensure_ascii=False).encode("utf-8"), urgent=urgent)

        r = send(req)
        opts = req["irodori"]
        fixed = "seconds" in opts  # the client chose the length
        if path.endswith("/duration") or fixed or req.get("response_format", "wav") != "wav":
            return r
        for factor in LONGER_BUDGETS:
            if r.status != 200 or not ends_abruptly(r.body):
                break
            scale = float(opts.get("duration_scale", 1.0)) * factor
            print(f"tts: speech cut at the end, again with duration_scale {scale:.2f}", file=sys.stderr, flush=True)
            r = send({**req, "irodori": {**opts, "duration_scale": round(scale, 3)}})
        return r

    def health(self) -> dict:
        e = self.engine
        present = self._models_present()
        return {
            "status": "ok" if all(present.values()) and e.candidates else "degraded",
            "busy": e.busy,
            "loaded": e.device is not None,
            "device": e.device,
            "devices": [c.name for c in e.candidates],
            "checkpoint": e.checkpoint,
            "load_sec": e.load_sec,
            "attempts": e.attempts,
            "models": present,
        }

    def _models_present(self) -> dict[str, bool]:
        checkpoint = "/".join(self.engine.checkpoint.split("/")[:2])
        repos = list(dict.fromkeys([checkpoint, TTS_BASE_CHECKPOINT, CODEC_REPO, WATERMARK_REPO]))  # base: CPU
        if self.hf_home is None:
            return {}
        refs = {r: self.hf_home / "hub" / f"models--{r.replace('/', '--')}" / "refs" / "main" for r in repos}
        return {r: p.is_file() for r, p in refs.items()}


def _at_speed(path: str, data: bytes, speed: float) -> bytes:
    """The child's answer, `speed` times as fast: audio is stretched, a predicted duration is divided."""
    if path.endswith("/duration"):
        answer = json.loads(data)
        return json.dumps({**answer, "seconds": round(float(answer["seconds"]) / speed, 3)}).encode("utf-8")
    return stretch(data, speed)


def _json(status: int, payload: dict) -> tuple[int, bytes, str, dict[str, str]]:
    return status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", {}


def make_handler(service: TtsService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "lss-tts"

        def _send(self, status: int, data: bytes, ctype: str, headers: dict[str, str]) -> None:
            self.send_response(status)
            for k, v in {"Content-Type": ctype, "Content-Length": str(len(data)), **headers}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(*_json(200, service.health()))
            else:
                self._send(*_json(404, _error("not_found", "non_retryable_input", "unknown path")))

        def do_POST(self) -> None:  # noqa: N802
            if not service.authorized(self.headers.get("Authorization")):
                self._send(*_json(401, _error("unauthorized", "non_retryable_input", "missing or wrong bearer token")))
                return
            if self.path == "/unload":
                self._send(*_json(200, {"unloaded": service.engine.unload()}))
                return
            if self.path not in SPEECH_PATHS:
                self._send(*_json(404, _error("not_found", "non_retryable_input", "unknown path")))
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 <= length <= MAX_BODY:
                msg = f"body must be <= {MAX_BODY} bytes"
                self._send(*_json(413, _error("body_too_large", "non_retryable_input", msg)))
                return
            try:
                body = json.loads(self.rfile.read(length) or b"null")
            except ValueError:
                self._send(*_json(400, _error("bad_json", "non_retryable_input", "body is not valid JSON")))
                return
            urgent = (self.headers.get(PRIORITY_HEADER) or "").strip().lower() == PRIORITY_PREVIEW
            self._send(*service.speech(self.path, body, urgent=urgent))

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"tts: {self.address_string()} {fmt % args}\n")

    return Handler


def download(args: list[str]) -> int:
    """Fetch the pinned model revisions into $HF_HOME. The service itself is offline and never downloads."""
    if args:
        print("usage: python -m lss.tts.service download", file=sys.stderr)
        return 2
    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import snapshot_download

    for repo, (commit, files) in MODELS.items():
        snapshot = Path(snapshot_download(repo, revision=commit, allow_patterns=files))
        # The engine asks for `main`: point it at the reviewed commit, so offline lookups find it.
        ref = snapshot.parents[1] / "refs" / "main"
        ref.parent.mkdir(exist_ok=True)
        ref.write_text(commit, encoding="utf-8")
        print(f"{repo}@{commit[:12]}: {snapshot}", flush=True)
    return 0


def _idle_loop(engine: Engine, idle_sec: int) -> None:
    while True:
        time.sleep(min(idle_sec, 10))
        if engine.unload_if_idle(idle_sec):
            print(f"tts: model unloaded after {idle_sec} s idle", file=sys.stderr, flush=True)


def _load_cfg(path: str | None) -> Config | None:
    p = Path(path or os.environ.get("LSS_CONFIG", "/config/config.yaml"))
    if p.is_file():
        return load_config(p)
    if path:
        raise SystemExit(f"config not found: {p}")
    return None


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["download"]:
        return download(argv[1:])
    ap = argparse.ArgumentParser(prog="lss.tts.service")
    ap.add_argument("--host", default=os.environ.get("LSS_TTS_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("LSS_TTS_PORT", "8093")))
    ap.add_argument("--config", help="config.yaml (default: $LSS_CONFIG or /config/config.yaml if present)")
    args = ap.parse_args(argv)
    cfg = _load_cfg(args.config)
    settings = cfg.tts if cfg else TtsSettings()
    engine = Engine(
        candidates_for(cfg, task="tts"),
        checkpoint=os.environ.get("LSS_TTS_MODEL") or (cfg.models.tts if cfg else DEFAULT_TTS_CHECKPOINT),
        min_free_vram_mb=settings.min_free_vram_mb,
    )
    service = TtsService(engine, api_key=os.environ.get("LSS_TTS_API_KEY"), hf_home=os.environ.get("HF_HOME"))
    if settings.idle_unload_sec:
        threading.Thread(target=_idle_loop, args=(engine, settings.idle_unload_sec), daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(service))
    devices = ", ".join(c.name for c in engine.candidates)
    print(f"tts service on :{args.port}, devices {devices}", file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    finally:
        engine.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
