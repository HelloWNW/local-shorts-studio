"""ASR pure logic: device selection, SRT formatting, speech ratio / speechless, language windows."""

import pytest

from lss.asr.core import (
    aggregate_language,
    is_speechless,
    pick_windows,
    speech_ratio,
)
from lss.asr.devices import Candidate, candidates_for
from lss.asr.srt import format_timestamp, to_srt
from lss.config import Config

U0 = "GPU-00000000-0000-0000-0000-000000000000"
U1 = "GPU-00000000-0000-0000-0000-000000000001"
U2 = "GPU-00000000-0000-0000-0000-000000000002"


def three_gpu_config(asr=("gpu2", "gpu1", "cpu"), *, fallback=True):
    return Config.model_validate(
        {
            "allow_cpu_fallback": fallback,
            "gpus": {
                "gpu0": {"uuid": U0, "slot": "llm-a"},
                "gpu1": {"uuid": U1, "slot": "llm-b"},
                "gpu2": {"uuid": U2, "slot": "llm-c"},
            },
            "placement": {"text_llm": ["gpu0", "gpu1"], "vlm": ["gpu1", "gpu0"], "asr": list(asr)},
            "models": {
                "text_llm": {"file": "t.gguf"},
                "vlm": {"file": "v.gguf", "mmproj": "m.gguf"},
                "asr": "large-v3-turbo",
            },
        }
    )


# --- device selection -------------------------------------------------------


def test_candidates_follow_placement_order_with_uuids():
    cands = candidates_for(three_gpu_config())
    assert [c.name for c in cands] == ["gpu2", "gpu1", "cpu"]
    assert cands[0] == Candidate("gpu2", "cuda", U2, ("int8_float16", "int8"))
    assert cands[1].uuid == U1
    assert cands[2] == Candidate("cpu", "cpu", None, ("int8",))


def test_cpu_appended_when_placement_has_no_cpu():
    cands = candidates_for(three_gpu_config(asr=("gpu1",)))
    assert [c.name for c in cands] == ["gpu1", "cpu"]


def test_without_cpu_fallback_only_the_gpus_are_tried():
    assert [c.name for c in candidates_for(three_gpu_config(fallback=False))] == ["gpu2", "gpu1"]
    assert [c.name for c in candidates_for(three_gpu_config(("cpu",), fallback=False))] == ["cpu"]


def test_device_cpu_override_skips_gpus():
    assert [c.name for c in candidates_for(three_gpu_config(), device="cpu")] == ["cpu"]


def test_device_named_gpu_is_the_only_candidate():
    cands = candidates_for(three_gpu_config(), device="gpu0")
    assert [(c.name, c.uuid) for c in cands] == [("gpu0", U0)]


def test_device_unknown_gpu_rejected():
    with pytest.raises(ValueError, match="unknown device 'gpu9'"):
        candidates_for(three_gpu_config(), device="gpu9")


def test_no_config_means_cpu_only():
    assert [c.name for c in candidates_for(None)] == ["cpu"]
    with pytest.raises(ValueError, match="needs a config"):
        candidates_for(None, device="gpu0")


def test_child_env_pins_gpu_by_uuid_not_index():
    gpu = candidates_for(three_gpu_config())[0]
    assert gpu.child_env({"PATH": "/bin", "CUDA_VISIBLE_DEVICES": "0,1,2"}) == {
        "PATH": "/bin",
        "CUDA_VISIBLE_DEVICES": U2,
    }
    cpu = Candidate("cpu", "cpu", None, ("int8",))
    assert cpu.child_env({"CUDA_VISIBLE_DEVICES": "0"})["CUDA_VISIBLE_DEVICES"] == ""


# --- SRT --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sec", "expected"),
    [
        (0, "00:00:00,000"),
        (1.2344, "00:00:01,234"),
        (1.2356, "00:00:01,236"),
        (59.9996, "00:01:00,000"),
        (3725.5, "01:02:05,500"),
        (-0.3, "00:00:00,000"),
    ],
)
def test_format_timestamp(sec, expected):
    assert format_timestamp(sec) == expected


def test_to_srt_numbers_cues_and_skips_empty_text():
    segs = [
        {"start": 0.0, "end": 1.5, "text": " Hello there. "},
        {"start": 1.5, "end": 2.0, "text": "   "},
        {"start": 2.0, "end": 4.25, "text": "Second line"},
    ]
    assert to_srt(segs) == (
        "1\n00:00:00,000 --> 00:00:01,500\nHello there.\n\n2\n00:00:02,000 --> 00:00:04,250\nSecond line\n"
    )


def test_to_srt_fixes_zero_length_cue_and_empty_input():
    assert "00:00:01,000 --> 00:00:01,001" in to_srt([{"start": 1.0, "end": 1.0, "text": "x"}])
    assert to_srt([]) == ""


# --- speech ratio / speechless ----------------------------------------------


def test_speech_ratio_merges_overlaps_and_clips_to_duration():
    assert speech_ratio([(0, 2), (1, 3), (9, 12)], duration=10) == pytest.approx(0.4)
    assert speech_ratio([], duration=10) == 0.0
    assert speech_ratio([(0, 1)], duration=0) == 0.0


@pytest.mark.parametrize(("ratio", "flag"), [(0.0, True), (0.099, True), (0.10, False), (0.8, False)])
def test_is_speechless_threshold(ratio, flag):
    assert is_speechless(ratio, min_speech_ratio=0.10) is flag


# --- language detection on speech windows -----------------------------------


def test_pick_windows_spreads_over_speech():
    assert pick_windows(total=10, window=30, max_windows=3) == [(0, 10)]
    assert pick_windows(total=90, window=30, max_windows=3) == [(0, 30), (30, 60), (60, 90)]
    # 10 full windows -> first, middle, last
    assert pick_windows(total=300, window=30, max_windows=3) == [(0, 30), (150, 180), (270, 300)]
    # a short tail is dropped when a full window exists
    assert pick_windows(total=31, window=30, max_windows=3, min_len=5) == [(0, 30)]
    assert pick_windows(total=0, window=30, max_windows=3) == []


def test_aggregate_language_averages_windows():
    lang, conf, warnings = aggregate_language(
        [
            [("en", 0.9), ("es", 0.1)],
            [("es", 0.6), ("en", 0.4)],
            [("en", 0.8), ("es", 0.2)],
        ]
    )
    assert lang == "en"
    assert conf == pytest.approx(0.7)
    assert warnings == []


def test_aggregate_language_low_confidence_warns():
    lang, conf, warnings = aggregate_language([[("ko", 0.45), ("ja", 0.40), ("zh", 0.15)]])
    assert lang == "ko"
    assert conf == pytest.approx(0.45)
    assert any("low language confidence" in w for w in warnings)


def test_aggregate_language_requires_windows():
    with pytest.raises(ValueError):
        aggregate_language([])
