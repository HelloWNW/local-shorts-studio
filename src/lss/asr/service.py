"""asr service: a small HTTP API on lss-internal (issue #23). Stdlib only (plus faster-whisper in the workers).

    POST /transcribe  {"job_id": "..."} or {"path": "<job_id>/src/video.mp4"},
                      optional "language" (force), "model" (one model for every device), "device" (cpu or a GPU name),
                      "keep_loaded" (true: leave the model on the GPU for the next request; default false)
        200 {"job_id", "source", "language", "speechless", "device", "model", "timings", "warnings",
             "files": {"srt", "vtt", "transcript"}, "srt", "vtt", ...}
            outputs written to <jobs_dir>/<job_id>/asr/{source.srt, source.vtt, transcript.json}
        4xx/5xx {"error": {"code", "class", "message"}}
    POST /transcribe/<job_id>/cancel  200 {"job_id", "cancelled": bool}  (answers once the worker is gone)
    POST /unload      200 {"unloaded": true|false}   free a kept model (the GPU broker calls this)
    GET  /health      200 {"status": "ok"|"degraded", "busy", "loaded", "devices", "models", "cuda_devices", ...}

    python -m lss.asr.service [--port 8091] [--jobs-dir /data/jobs] [--config /config/config.yaml]
    python -m lss.asr.service download <model>...     explicit model download into $HF_HOME (needs network);
                                                     "speechbrain" and "pyannote" are the
                                                     speaker models (lss.asr.voices)

The input comes from the #21 ingest bundle (<job>/src/video.*, meta.json, subtitles/). Devices follow
placement.asr with fallback, then CPU (lss.asr.devices); each attempt runs in a worker process pinned to one GPU by
UUID. Model weights are read from the mounted models volume (HF_HOME, offline); the service never downloads.
Design: docs/decisions/subtitle-approach.md.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import socket
import sys
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from lss import jobscope
from lss.asr import runner, voices
from lss.asr.core import script_hint
from lss.asr.devices import candidates_for
from lss.asr.engine import track_transcript
from lss.asr.platform import choose_tracks, normalize_lang
from lss.asr.srt import to_srt
from lss.asr.subs import parse_subtitles, to_vtt
from lss.config import Config, load_config

SCHEMA_VERSION = 1
CANCEL_RE = re.compile(r"^/transcribe/([A-Za-z0-9][A-Za-z0-9_-]{0,63})/cancel$")
JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
LANG_RE = re.compile(r"^[a-z]{2,3}$")
MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}(/[A-Za-z0-9][A-Za-z0-9._-]{0,63})?$")
DEVICE_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
MAX_BODY = 16 * 1024
MAX_TRACKS = 5
MAX_TRACK_BYTES = 5 * 1024 * 1024
MEDIA_GLOBS = ("video.*", "audio.*")
DEFAULT_GPU_MODEL, DEFAULT_CPU_MODEL = "large-v3-turbo", "small"
STATUS_BY_CLASS = {"non_retryable_input": 422, "busy": 503, "retryable_device": 503, "non_retryable_internal": 500}

RunAsr = Callable[..., runner.AsrResult]


class BadRequest(ValueError):
    def __init__(self, message: str, code: str = "bad_request", status: int = 400):
        super().__init__(message)
        self.code, self.status = code, status


def _error(code: str, cls: str, message: str) -> dict:
    return {"error": {"code": code, "class": cls, "message": message}}


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


class AsrService:
    def __init__(
        self,
        jobs_dir: str | Path,
        cfg: Config | None = None,
        *,
        run_asr: RunAsr = runner.run_asr,
        gpu_model: str | None = None,
        cpu_model: str | None = None,
    ):
        self.jobs_dir = Path(jobs_dir).resolve()
        self.cfg = cfg
        self.run_asr = run_asr
        self.worker = runner.ResidentWorker()
        self.gpu_model = gpu_model or (cfg.models.asr if cfg else DEFAULT_GPU_MODEL)
        self.cpu_model = cpu_model or (cfg.models.asr_cpu if cfg else DEFAULT_CPU_MODEL)
        self._lock = threading.Lock()
        self._busy = False
        self._jobs = jobscope.Jobs()

    # ---------- request -> job ----------
    def _job_dir(self, job_id: str) -> Path:
        d = (self.jobs_dir / job_id).resolve()
        if d.parent != self.jobs_dir:
            raise BadRequest("job_id escapes the jobs directory")
        return d

    def parse(self, body) -> dict:
        if not isinstance(body, dict):
            raise BadRequest("body must be a JSON object")
        unknown = set(body) - {"job_id", "path", "language", "model", "device", "keep_loaded"}
        if unknown:
            raise BadRequest(f"unknown field(s): {', '.join(sorted(unknown))}")
        job_id, path = body.get("job_id"), body.get("path")
        if (job_id is None) == (path is None):
            raise BadRequest("give exactly one of job_id or path")
        if path is not None:
            if not isinstance(path, str) or not path or len(path) > 512:
                raise BadRequest("path must be a non-empty string")
            p = Path(path)
            full = (p if p.is_absolute() else self.jobs_dir / p).resolve()
            try:
                rel = full.relative_to(self.jobs_dir)
            except ValueError:
                raise BadRequest("path must be inside the jobs directory", "path_outside_jobs") from None
            if len(rel.parts) < 2:
                raise BadRequest("path must be a file inside a job directory: <job_id>/...")
            job_id, media = rel.parts[0], full
        if not isinstance(job_id, str) or not JOB_ID_RE.match(job_id):
            raise BadRequest("job_id must match [A-Za-z0-9][A-Za-z0-9_-]{0,63}")
        job_dir = self._job_dir(job_id)
        if path is None:
            found = [m for g in MEDIA_GLOBS for m in sorted((job_dir / "src").glob(g)) if m.is_file()]
            if not found:
                raise BadRequest(f"no video or audio in {job_id}/src/", "input_not_found", 404)
            media = found[0]
        if not media.is_file():
            raise BadRequest(f"input not found: {media.relative_to(self.jobs_dir)}", "input_not_found", 404)
        lang = body.get("language")
        if lang is not None and (not isinstance(lang, str) or not LANG_RE.match(lang)):
            raise BadRequest("language must be a 2-3 letter lowercase code, e.g. en")
        model = body.get("model")
        if model is not None and (not isinstance(model, str) or not MODEL_RE.match(model) or ".." in model):
            raise BadRequest("model must be a model name such as large-v3-turbo or org/name")
        device = body.get("device")
        if device is not None and (not isinstance(device, str) or not DEVICE_RE.match(device)):
            raise BadRequest("device must be cpu or a GPU name from config")
        keep = body.get("keep_loaded", False)
        if not isinstance(keep, bool):
            raise BadRequest("keep_loaded must be true or false")
        return {
            "keep_loaded": keep,
            "job_id": job_id,
            "job_dir": job_dir,
            "media": media,
            "language": lang,
            "model": model,
            "device": device,
        }

    # ---------- bundle: hints and platform tracks ----------
    def _bundle(self, job_dir: Path) -> tuple[dict, list[dict], list[dict], list[dict], list[str]]:
        """(meta, manual tracks with cues, auto tracks, all saved tracks, warnings) from <job>/src/."""
        src = job_dir / "src"
        warnings: list[str] = []
        meta: dict = {}
        try:
            meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as e:
            warnings.append(f"meta.json unreadable: {e}")
        tracks = [t for t in (meta.get("subtitles") or []) if isinstance(t, dict) and t.get("file")]

        def load(t: dict) -> dict | None:
            f = (src / str(t["file"])).resolve()
            if src.resolve() not in f.parents or not f.is_file() or f.stat().st_size > MAX_TRACK_BYTES:
                warnings.append(f"subtitle track {t['file']} skipped (missing, too large or outside src/)")
                return None
            try:
                cues = parse_subtitles(f.read_text(encoding="utf-8", errors="replace"))
            except OSError as e:
                warnings.append(f"subtitle track {t['file']} unreadable: {e}")
                return None
            return {
                "file": t["file"],
                "lang": t.get("lang"),
                "kind": t.get("kind"),
                "source_language": bool(t.get("source_language")),
                "cues": cues,
            }

        manual = [x for t in tracks if t.get("kind") == "manual" for x in [load(t)] if x][:MAX_TRACKS]
        auto = [x for t in tracks if t.get("kind") == "auto" for x in [load(t)] if x][:MAX_TRACKS]
        return meta, manual, auto, tracks, warnings

    # ---------- run ----------
    def cancel(self, job_id: str) -> tuple[int, dict]:
        return 200, {"job_id": job_id, "cancelled": self._jobs.cancel(job_id)}

    def transcribe(self, body, caller: socket.socket | None = None) -> tuple[int, dict]:
        try:
            req = self.parse(body)
        except BadRequest as e:
            return e.status, _error(e.code, "non_retryable_input", str(e))
        with self._lock:
            if self._busy:
                return 503, _error("busy", "busy", "another transcription is running; retry later")
            self._busy = True

        def free() -> None:
            try:
                if not req["keep_loaded"]:
                    self.worker.stop()
            finally:
                with self._lock:
                    self._busy = False

        try:
            with self._jobs.run(req["job_id"], "asr", caller, on_exit=free):
                return self._transcribe(req)
        except jobscope.Cancelled:
            return 409, _error("cancelled", "non_retryable_internal", f"transcription of {req['job_id']} was cancelled")
        except Exception as e:  # noqa: BLE001  one bad job must not kill the service
            return 500, _error("internal", "non_retryable_internal", f"{type(e).__name__}: {e}")

    def unload(self) -> dict:
        return {"unloaded": self.worker.stop()}

    def _transcribe(self, req: dict) -> tuple[int, dict]:
        try:
            candidates = candidates_for(self.cfg, req["device"])
        except ValueError as e:
            return 422, _error("bad_device", "non_retryable_input", str(e))
        meta, manual, auto, tracks, warnings = self._bundle(req["job_dir"])
        policy = self.cfg.asr.platform_subtitles if self.cfg else "prefer_manual"
        hints = {
            "script": script_hint([meta.get("title"), meta.get("description")]),
            "languages": [normalize_lang(t.get("lang")) for t in manual],
        }
        twin_default = self.cfg.asr.hi_ur_default if self.cfg else "ur"
        model = req["model"] or self.gpu_model
        cpu_model = req["model"] or self.cpu_model
        try:
            res = self.run_asr(
                req["media"],
                candidates,
                model=model,
                cpu_model=cpu_model,
                language=req["language"],
                hints=hints,
                twin_default=twin_default,
                platform_tracks=[{k: t[k] for k in ("file", "lang", "cues")} for t in manual]
                if policy == "prefer_manual"
                else None,
                spawn=self.worker,
            )
            rec = res.to_dict()
        except runner.AsrError as e:
            fallback = self._auto_fallback(auto, req["language"], str(e), e.attempts) if policy != "never" else None
            if fallback is None:
                return 503, {
                    **_error("asr_failed", "retryable_device", str(e)),
                    "attempts": e.attempts,
                }
            rec = fallback
        rec["warnings"] = warnings + list(rec.get("warnings") or [])
        spoken = rec.get("language")
        _, _, refs = choose_tracks(tracks, spoken)
        return 200, self._write(req, rec, refs)

    def _auto_fallback(self, auto: list[dict], language: str | None, error: str, attempts: list) -> dict | None:
        """ASR failed on every device: use the platform's automatic track in the original language, if any.
        Auto-translated tracks (any other auto track) are never used."""
        for t in auto:
            lang = normalize_lang(t.get("lang"))
            original = str(t.get("lang", "")).endswith("-orig") or t.get("source_language")
            if not t["cues"] or not original or (language and lang != language):
                continue
            sentences, cues = track_transcript(t["cues"], lang)
            return {
                "source": "platform_auto",
                "platform_track": t["file"],
                "language": lang,
                "language_confidence": None,
                "language_forced": False,
                "language_windows": [],
                "language_runs": [],
                "speechless": False,
                "speech_ratio": None,
                "duration_sec": None,
                "model": None,
                "device": None,
                "device_uuid": None,
                "compute_type": None,
                "words": None,
                "sentences": sentences,
                "cues": cues,
                "segments": [],
                "warnings": [f"asr failed on every device, used the platform's automatic track: {error}"],
                "timings": {},
                "attempts": attempts,
            }
        return None

    def _write(self, req: dict, rec: dict, refs: list[dict]) -> dict:
        out_dir = req["job_dir"] / "asr"
        out_dir.mkdir(parents=True, exist_ok=True)
        cues = rec.get("cues") or []
        srt, vtt = to_srt(cues), to_vtt(cues)
        transcript = {
            "schema": SCHEMA_VERSION,
            "job_id": req["job_id"],
            "input": str(req["media"].relative_to(self.jobs_dir)),
            "source": rec.get("source", "asr"),
            "platform_track": rec.get("platform_track"),
            "reference_tracks": [{"lang": t.get("lang"), "file": t.get("file")} for t in refs],
            **{
                k: rec.get(k)
                for k in (
                    "language",
                    "language_confidence",
                    "language_forced",
                    "language_windows",
                    "language_runs",
                    "speechless",
                    "speech_ratio",
                    "duration_sec",
                    "model",
                    "device",
                    "device_uuid",
                    "compute_type",
                    "sentences",
                    "words",
                    "cues",
                    "voices",
                    "diarizer",
                    "warnings",
                    "timings",
                    "attempts",
                )
            },  # fmt: skip
        }
        _write_atomic(out_dir / "source.srt", srt)
        _write_atomic(out_dir / "source.vtt", vtt)
        _write_atomic(out_dir / "transcript.json", json.dumps(transcript, ensure_ascii=False, indent=1) + "\n")
        rel = f"{req['job_id']}/asr"
        summary = {k: transcript[k] for k in transcript if k not in ("sentences", "words", "cues")}
        files = {"srt": f"{rel}/source.srt", "vtt": f"{rel}/source.vtt", "transcript": f"{rel}/transcript.json"}
        return {**summary, "files": files, "srt": srt, "vtt": vtt}

    # ---------- health ----------
    def health(self) -> dict:
        info: dict = {
            "busy": self._busy,
            "loaded": self.worker.device is not None,
            "jobs_dir_ok": self.jobs_dir.is_dir(),
        }
        try:
            info["devices"] = [c.name for c in candidates_for(self.cfg)]
        except ValueError as e:
            info["devices"], info["config_error"] = [], str(e)
        info |= self._runtime()
        info["models"] = {"gpu": self.gpu_model, "cpu": self.cpu_model, "present": self._models_present()}
        needed = [self.cpu_model] + ([self.gpu_model] if any(d != "cpu" for d in info["devices"]) else [])
        ok = info["faster_whisper"] and info["jobs_dir_ok"] and all(info["models"]["present"].get(m) for m in needed)
        info["status"] = "ok" if ok else "degraded"
        return info

    def _runtime(self) -> dict:
        """faster-whisper version and CUDA device count as CTranslate2 sees them (None/0 + import_error if missing)."""
        try:
            import ctranslate2
            import faster_whisper
        except ImportError as e:
            return {"faster_whisper": None, "cuda_devices": 0, "import_error": str(e)}
        return {"faster_whisper": faster_whisper.__version__, "cuda_devices": ctranslate2.get_cuda_device_count()}

    def _models_present(self) -> dict[str, bool]:
        out = {}
        for m in dict.fromkeys([self.gpu_model, self.cpu_model]):
            try:
                from faster_whisper.utils import download_model

                download_model(m, local_files_only=True)
                out[m] = True
            except Exception:  # noqa: BLE001  not cached (or faster-whisper missing)
                out[m] = False
        return out


def make_handler(service: AsrService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "lss-asr"

        def _send(self, status: int, payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            with contextlib.suppress(ConnectionError):  # a caller that hung up
                self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(200, service.health())
            else:
                self._send(404, _error("not_found", "non_retryable_input", "unknown path"))

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/unload":
                self._send(200, service.unload())
                return
            if m := CANCEL_RE.match(self.path):
                self._send(*service.cancel(m.group(1)))
                return
            if self.path != "/transcribe":
                self._send(404, _error("not_found", "non_retryable_input", "unknown path"))
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                self._send(413, _error("body_too_large", "non_retryable_input", f"body must be <= {MAX_BODY} bytes"))
                return
            try:
                body = json.loads(self.rfile.read(length) or b"null")
            except ValueError:
                self._send(400, _error("bad_json", "non_retryable_input", "body is not valid JSON"))
                return
            self._send(*service.transcribe(body, self.connection))

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"asr: {self.address_string()} {fmt % args}\n")

    return Handler


def _load_cfg(path: str | None) -> Config | None:
    p = Path(path or os.environ.get("LSS_CONFIG", "/config/config.yaml"))
    if p.is_file():
        return load_config(p)
    if path:
        raise SystemExit(f"config not found: {p}")
    return None


def download(models: list[str]) -> int:
    """Explicit model download into $HF_HOME (run where the network is allowed; the service itself is offline)."""
    from faster_whisper.utils import download_model

    os.environ.pop("HF_HUB_OFFLINE", None)
    for m in models:
        print(f"{m}: {voices.download(m) if m in voices.MODELS else download_model(m)}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["download"]:
        if len(argv) < 2:
            print("usage: python -m lss.asr.service download <model>...", file=sys.stderr)
            return 2
        return download(argv[1:])
    ap = argparse.ArgumentParser(prog="lss.asr.service")
    ap.add_argument("--host", default=os.environ.get("LSS_ASR_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("LSS_ASR_PORT", "8091")))
    ap.add_argument("--jobs-dir", default=os.environ.get("LSS_JOBS_DIR", "/data/jobs"))
    ap.add_argument(
        "--config", default=None, help="config.yaml (default: $LSS_CONFIG or /config/config.yaml if present)"
    )
    args = ap.parse_args(argv)
    cfg = _load_cfg(args.config)
    service = AsrService(
        args.jobs_dir,
        cfg,
        gpu_model=os.environ.get("LSS_ASR_MODEL") or None,
        cpu_model=os.environ.get("LSS_ASR_CPU_MODEL") or None,
    )
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(service))
    devices = ", ".join(service.health()["devices"]) or "none"
    print(f"asr service on :{args.port}, jobs {args.jobs_dir}, devices {devices}", file=sys.stderr, flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
