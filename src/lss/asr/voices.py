"""Who is talking: group the speech by voice (S1, S2, ...), for the subtitle speaker labels.

Two backends, both on the CPU, both read from $HF_HOME (the service is offline, see services/asr/README.md):

- `speechbrain` (default, no account needed): words are cut into units (sentences and pauses), each unit is turned
  into an ECAPA speaker embedding and the units are clustered by cosine similarity. Short units are unreliable, so
  they never start a voice of their own: they join the closest one, or stay without a voice.
- `pyannote` (speaker-diarization-3.1, gated: the download needs a Hugging Face token whose account accepted the
  model terms): its speaker turns, each word taking the voice of the turn it lies in.

The models are passed in, so the grouping runs with fakes in tests.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from lss.asr.segment import FINAL_MARKS, _ends_with

SAMPLE_RATE = 16000
BACKEND_ENV = "LSS_ASR_DIARIZER"  # speechbrain | pyannote (then speechbrain if it fails) | none
DEFAULT_BACKEND = "speechbrain"
TOKEN_ENV, TOKEN_FILE_ENV = "HF_TOKEN", "LSS_HF_TOKEN_FILE"  # only for the download of a gated model
MODELS = {  # backend -> its repositories with pinned revisions
    "speechbrain": [("speechbrain/spkrec-ecapa-voxceleb", "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286")],  # Apache-2.0
    "pyannote": [  # the pipeline and the two models it names; the first two are gated (MIT)
        ("pyannote/speaker-diarization-3.1", "84fd25912480287da0247647c3d2b4853cb3ee5d"),
        ("pyannote/segmentation-3.0", "e66f3d3b9eb0873085418a7b813d3b369bf160bb"),
        ("pyannote/wespeaker-voxceleb-resnet34-LM", "837717ddb9ff5507820346191109dc79c958d614"),  # CC-BY-4.0
    ],
}

UNIT_PAUSE_SEC, MAX_UNIT_SEC = 0.5, 8.0
MIN_EMBED_SEC = 0.4  # less audio than this says nothing about the voice
MIN_FOUND_SEC = 1.0  # only a unit this long may start a voice
MERGE_SIM = 0.25  # cosine similarity, duration-weighted over the unit pairs of two groups
ASSIGN_SIM = 0.1  # a short unit joins a voice only when it is at least this close
NEIGHBOUR_GAP_SEC = 0.3  # a unit too short to embed takes the voice of the unit it touches
MAX_VOICES = 6

Embed = Callable[[Any], Sequence[float]]  # 16 kHz mono float32 samples -> embedding
Turns = Callable[[Any], list[tuple[float, float, str]]]  # the same samples -> [(start, end, speaker)]
Diarizer = Callable[[Any, Sequence[dict]], list[str | None]]  # (audio, words) -> a voice id per word


def units(words: Sequence[dict]) -> list[tuple[int, int]]:
    """Word ranges [i, j) that one person most likely says: end at sentence marks, pauses or the maximum length."""
    out, start = [], 0
    for i in range(len(words)):
        last = i == len(words) - 1
        if (
            last
            or _ends_with(words[i]["word"], FINAL_MARKS)
            or words[i + 1]["start"] - words[i]["end"] >= UNIT_PAUSE_SEC
            or words[i + 1]["end"] - words[start]["start"] > MAX_UNIT_SEC
        ):
            out.append((start, i + 1))
            start = i + 1
    return out


def _unit_vector(v: Sequence[float]) -> list[float]:
    values = [float(x) for x in v]
    norm = sum(x * x for x in values) ** 0.5
    return [x / norm for x in values] if norm else values


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def cluster(vectors: Sequence[list[float] | None], seconds: Sequence[float]) -> list[int | None]:
    """A group number per unit (None: unknown). `vectors`: unit-length embeddings, None for units too short."""
    have = [i for i, v in enumerate(vectors) if v is not None]
    core = [i for i in have if seconds[i] >= MIN_FOUND_SEC] or have
    # A group is (members, sum of seconds * vector, sum of seconds): their dot over the weights is the mean
    # similarity of all pairs, weighted by duration.
    groups = [([i], [seconds[i] * x for x in vectors[i]], seconds[i]) for i in core]
    while len(groups) > 1:
        best, a, b = max(
            (_dot(x[1], y[1]) / (x[2] * y[2]), m, n)
            for m, x in enumerate(groups)
            for n, y in enumerate(groups)
            if m < n
        )
        if best < MERGE_SIM:
            break
        x, y = groups[a], groups.pop(b)
        groups[a] = (x[0] + y[0], [p + q for p, q in zip(x[1], y[1], strict=True)], x[2] + y[2])
    groups.sort(key=lambda g: -g[2])
    groups = groups[:MAX_VOICES]
    out: list[int | None] = [None] * len(vectors)
    for g, (members, _, _) in enumerate(groups):
        for i in members:
            out[i] = g
    for i in have:  # short units (and those of groups beyond the cap) join the closest voice
        if out[i] is None and groups:
            sim, g = max((_dot(total, vectors[i]) / weight, g) for g, (_, total, weight) in enumerate(groups))
            if sim >= ASSIGN_SIM or len(groups) == 1:
                out[i] = g
    return out


def name_voices(labels: Sequence[object]) -> list[str | None]:
    """Any speaker labels -> S1, S2, ... in order of first speech (None stays)."""
    names: dict[object, str] = {}
    for x in labels:
        if x is not None and x not in names:
            names[x] = f"S{len(names) + 1}"
    return [None if x is None else names[x] for x in labels]


def by_embedding(audio: Any, words: Sequence[dict], embed: Embed) -> list[str | None]:
    """The speechbrain backend: one embedding per unit, clustered."""
    ranges = units(words)
    spans = [(words[i]["start"], words[j - 1]["end"]) for i, j in ranges]
    seconds = [max(0.0, e - s) for s, e in spans]
    vectors = [
        _unit_vector(embed(audio[int(s * SAMPLE_RATE) : int(e * SAMPLE_RATE)])) if d >= MIN_EMBED_SEC else None
        for (s, e), d in zip(spans, seconds, strict=True)
    ]
    groups = cluster(vectors, seconds)
    found = {g for g in groups if g is not None}
    if len(found) == 1:  # nobody else to tell apart
        groups = [next(iter(found))] * len(spans)
    else:
        for i, g in enumerate(groups):  # too short to embed: the voice of the unit right next to it
            if g is not None or vectors[i] is not None:
                continue
            near = []
            if i and spans[i][0] - spans[i - 1][1] < NEIGHBOUR_GAP_SEC and groups[i - 1] is not None:
                near.append((spans[i][0] - spans[i - 1][1], groups[i - 1]))
            if i + 1 < len(spans) and spans[i + 1][0] - spans[i][1] < NEIGHBOUR_GAP_SEC and groups[i + 1] is not None:
                near.append((spans[i + 1][0] - spans[i][1], groups[i + 1]))
            groups[i] = min(near)[1] if near else None
    return name_voices([g for (i, j), g in zip(ranges, groups, strict=True) for _ in range(i, j)])


def by_turns(words: Sequence[dict], turns: Sequence[tuple[float, float, str]]) -> list[str | None]:
    """The pyannote backend: each word takes the speaker whose turns cover most of it."""
    if len({t[2] for t in turns}) == 1:
        return ["S1"] * len(words)
    out: list[str | None] = []
    for w in words:
        cover: dict[str, float] = {}
        for s, e, speaker in turns:
            overlap = min(w["end"], e) - max(w["start"], s)
            if overlap > 0:
                cover[speaker] = cover.get(speaker, 0.0) + overlap
        out.append(max(cover, key=cover.get) if cover else None)
    return name_voices(out)


def summary(words: Sequence[dict], ids: Sequence[str | None]) -> list[dict]:
    """[{"id", "seconds"}] per voice: the time its words take."""
    total: dict[str, float] = {}
    for w, v in zip(words, ids, strict=True):
        if v:
            total[v] = total.get(v, 0.0) + w["end"] - w["start"]
    return [{"id": v, "seconds": round(float(total[v]), 2)} for v in sorted(total, key=lambda x: int(x[1:]))]


# ---------- the models ----------


def _local(repo: str, revision: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, revision=revision, local_files_only=True)


def load_speechbrain() -> Diarizer:
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    path = _local(*MODELS["speechbrain"][0])
    model = EncoderClassifier.from_hparams(
        source=path,
        savedir=path,
        overrides={"pretrained_path": path},  # hyperparams.yaml names the repo: read the files we have instead
        local_strategy=LocalStrategy.NO_LINK,  # the models volume is read-only
        run_opts={"device": "cpu"},
    )

    def embed(samples: Any) -> Any:
        return model.encode_batch(torch.from_numpy(samples.copy())[None])[0, 0].numpy()

    return lambda audio, words: by_embedding(audio, words, embed)


def _pyannote_config(folder: str) -> str:
    """The pipeline's config.yaml with the two models it names replaced by the pinned files we have (offline, and the
    hub's own lookup of an unpinned name would not find them)."""
    import yaml

    pipeline, *parts = (_local(*m) for m in MODELS["pyannote"])
    config = yaml.safe_load((Path(pipeline) / "config.yaml").read_text(encoding="utf-8"))
    for key, path in zip(("segmentation", "embedding"), parts, strict=True):
        config["pipeline"]["params"][key] = str(Path(path) / "pytorch_model.bin")
    out = Path(folder) / "config.yaml"
    out.write_text(yaml.safe_dump(config), encoding="utf-8")
    return str(out)


def load_pyannote() -> Diarizer:
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"  # no usage reporting
    import torch
    from pyannote.audio import Pipeline
    from pyannote.audio.pipelines import speaker_diarization

    # pyannote 4 fetches the community-1 pipeline's PLDA for every diarization pipeline, a third gated repository.
    # 3.1 clusters without it (AgglomerativeClustering), so it is not loaded.
    fetch_plda, speaker_diarization.get_plda = speaker_diarization.get_plda, lambda *args, **kwargs: None
    try:
        with tempfile.TemporaryDirectory(prefix="lss-pyannote-") as tmp:
            pipeline = Pipeline.from_pretrained(_pyannote_config(tmp))
    finally:
        speaker_diarization.get_plda = fetch_plda

    def turns(samples: Any) -> list[tuple[float, float, str]]:
        out = pipeline({"waveform": torch.from_numpy(samples.copy())[None], "sample_rate": SAMPLE_RATE})
        found = getattr(out, "exclusive_speaker_diarization", None) or getattr(out, "speaker_diarization", out)
        return [(t.start, t.end, str(speaker)) for t, _, speaker in found.itertracks(yield_label=True)]

    return lambda audio, words: by_turns(words, turns(audio))


def backends(name: str | None = None) -> list[tuple[str, Callable[[], Diarizer]]]:
    """The backends to try, in order: the one asked for ($LSS_ASR_DIARIZER), then the one that needs no account."""
    name = name or os.environ.get(BACKEND_ENV) or DEFAULT_BACKEND
    if name == "none":
        return []
    if name not in MODELS:
        raise ValueError(f"{BACKEND_ENV} must be speechbrain, pyannote or none, not {name!r}")
    loaders = {"speechbrain": load_speechbrain, "pyannote": load_pyannote}
    return [(n, loaders[n]) for n in dict.fromkeys([name, "speechbrain"])]


def _token() -> str | None:
    if token := os.environ.get(TOKEN_ENV, "").strip():
        return token
    path = os.environ.get(TOKEN_FILE_ENV)
    return Path(path).read_text(encoding="utf-8").strip() or None if path else None


def download(name: str) -> str:
    """Explicit model download into $HF_HOME (needs network). The token is passed to the hub and nowhere else."""
    from huggingface_hub import snapshot_download

    token = _token()
    return ", ".join(snapshot_download(repo, revision=revision, token=token) for repo, revision in MODELS[name])
