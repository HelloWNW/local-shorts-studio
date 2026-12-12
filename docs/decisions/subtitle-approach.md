# Decision: subtitling approach (source-language subtitles)

Issue #23, step 1. Feeds #8 (translation to Japanese and line rules). Uses the ingest bundle from #21.

**Status: decided 2026-12-12: option A** (see [Choice](#choice)).

## What this decides

The `asr` service turns audio into **timed source-language text**. #8 translates it into Japanese and cuts the
final Japanese lines. This doc settles:

1. when platform subtitles from the #21 bundle replace ASR;
2. the ASR engine and model sizes (GPU and CPU);
3. how cues are segmented;
4. the output formats;
5. language and speech detection.

Constraints: all inference runs locally (README C1), the source can be in any language (C5), and Pascal cards
need a CUDA 12 runtime with int8 (README §2.5). ASR may fall back to CPU (§5.1).

## Options

| | **faster-whisper** (current, #5) | **whisperX** | **Qwen3-ASR + Qwen3-ForcedAligner** | **Cohere Transcribe 2 / Nano** | **whisper.cpp** |
|---|---|---|---|---|---|
| What it is | Whisper on CTranslate2 | faster-whisper, then wav2vec2 forced alignment per language (+ optional diarization) | 0.6B / 1.7B LLM-style ASR, separate 0.6B aligner | 2B / 450M encoder-decoder | Whisper in C/C++ (GGML) |
| Languages | ~99 (Whisper) | ASR ~99; alignment only where a wav2vec2 model exists (default set ≈ 20–40 languages; others need a model picked by hand) | ASR 30 languages + Chinese dialects, **no Urdu, no Ukrainian/Hebrew listed** (trial: confused uk with ru/cs, he 41% CER); **aligner only 11** (zh, en, yue, fr, de, it, ja, ko, pt, ru, es) | **14** | ~99 (Whisper) |
| Accuracy | Whisper large-v3-turbo level | same text as faster-whisper (alignment changes timing only) | strong on its languages (vendor report) | vendor claims top of the Open ASR leaderboard; not checked independently; released Dec 2026 | same as Whisper |
| Word timestamps | yes (cross-attention + DTW); good enough for cue cutting, can be off by ~0.1–0.3 s at pauses | yes, tighter (phoneme alignment); none for languages without an align model | yes for the 11 aligner languages, up to 5 min per call | yes (Japanese per token) | yes (token level, rougher) |
| VRAM (measured on a GTX 1080 Ti unless noted) | **turbo int8: 1.6 GB peak**; large-v3 int8: 4.9 GB | + torch + align model ≈ 1–2 GB more (not measured) | **1.7B fp32 + aligner: 11.1 GB peak** (the whole card) | 2B fp16 ≈ 5 GB (not measured) | turbo q5/q8 ≈ 1–2 GB (not measured) |
| Pascal (CC 6.1) | **int8 works** (CTranslate2 runs it as int8_float32) | ASR part same; alignment needs torch | runs in fp32 only; **6× slower than real time** | fp32 only on Pascal, large | CUDA build works; no int8 tensor-core path |
| GPU speed on Pascal (measured below) | **turbo ≈ 7× faster than real time**; large-v3 ≈ 2.5× faster | ASR same + alignment pass | ≈ 6× *slower* than real time | not run | not run |
| CPU speed (measured below) | small int8 ≈ 0.8× real time; turbo int8 ≈ 3–5× real time | ASR same + alignment pass | not run | not run | not run |
| Image / deps | CTranslate2 + PyAV, no torch, small image | adds PyTorch + torchaudio + transformers (multi-GB image) | PyTorch + transformers (+ vLLM for speed) | PyTorch + transformers ≥ 5 | C++ binary, small |
| License | MIT (code), MIT (Whisper weights) | BSD-2 (code); align models have mixed licenses; pyannote models are gated | Apache-2.0 | Apache-2.0 | MIT |
| Maintenance | active (1.2.x, 2025–26); CTranslate2 active | active but slower; pins on torch versions break often | active (2026) | brand new | very active |
| Fit with #5 code | **already built**: placement fallback, UUID pinning, VAD, language windows, speechless | wraps faster-whisper, so #5 code mostly reusable | new stack | new stack | new stack, would replace #5 engine |

Also considered: **Meta Omnilingual ASR** (Apache-2.0, 1,600+ languages, 300M–7B). It has no language ID of its
own, takes at most 40 s of audio per call, and its trial image did not build (a `kenlm` dependency needs a
compiler in the image), so it was not measured. whisperX was not run: it changes word timing, not text or
language coverage.

## CPU trial (faster-whisper)

Synthetic clips made with macOS `say` (one voice per language, 13–20 s each), plus an English→Japanese
concatenation (36 s) and a 20 s tone + noise clip with no speech. Nothing is committed. Settings: int8,
beam 5, VAD on, word timestamps on, CPU only. CER is on letters and digits after NFKC normalisation, against
the script that was spoken. "x RT" means processing time divided by audio length (lower is faster).

| Model | Load | EN CER | JA CER | KO CER | ES CER | Lowest language-ID probability (4 clips) | Speed | Mixed EN→JA clip | No-speech clip |
|---|---|---|---|---|---|---|---|---|---|
| base | 2 s | 0.0% | 7.8% | 2.0% | 2.8% | 0.80 (es) | 0.3–0.7× RT | detected `en`; **the Japanese half came out translated into English** | 0 segments |
| small | 4 s | 0.9% | 3.9% | 2.0% | 0.5% | 0.98 | 0.8–1.1× RT | detected `ja`; **the English half was dropped** | 0 segments |
| large-v3-turbo | 13 s | 0.0% | 1.9% | 2.0% | 0.0% | 0.999 | 1.8–4.8× RT | detected `ja`; both halves correct, but as **two segments of 15 s and 20 s** | 0 segments |

Findings:

- **Accuracy:** turbo is clearly best, and the JA gap matters most for us (kanji choice, punctuation). Turbo
  also writes punctuation in Japanese; base and small often leave it out, which hurts sentence splitting.
  KO CER is the same for all three because every model writes 三十 as "30".
- **CPU fallback:** turbo on CPU is 2–5× slower than real time. A 10-minute video would take 20–50 minutes.
  `small` runs at about real time and is accurate on these clips, so it is the CPU default; `base` is too
  weak for Japanese.
- **Mixed languages:** a single language per file is a real risk. The smaller models either drop or *silently
  translate* the second language. faster-whisper's `multilingual=True` (per-segment language) made it worse:
  `small` still dropped English and turbo translated half the Japanese into English. So we handle this ourselves
  (see [Language and speech detection](#language-and-speech-detection)).
- **Segments are not cues:** Whisper's own segments can be 15–20 s long. Cues must be cut from word timestamps
  by our own rules (see [Segmentation](#segmentation)).
- **No-speech:** all models returned nothing on tone + noise; the VAD speech ratio from #5 is what flags it.
- **Compat:** PyAV 19 removed an argument that `faster_whisper.decode_audio` passes. Our worker already decodes
  audio itself (#5), so the service is not affected, but the service image should pin PyAV anyway.

These are synthetic clean voices: they rank the models but do not predict real-video accuracy. The GPU trial
below uses real speech.

## GPU trial: 16 languages on a GTX 1080 Ti (Pascal)

The owner asked for coverage of Turkish, Arabic, Russian, Urdu and similar languages, measured on GPU.
Setup:

- **Audio:** 8 real-speech test utterances per language from FLEURS (`google/fleurs`, CC-BY-4.0), plus one
  synthetic `say` clip per language where a macOS voice exists, the mixed EN→JA clip and the no-speech clip.
  432 transcriptions in total, no errors or crashes.
- **Hardware:** one GTX 1080 Ti (CC 6.1), pinned by UUID.
- **Models:** faster-whisper int8; Qwen3-ASR in fp32 (fp16 is very slow on Pascal) with its ForcedAligner.
- **Scoring:** language is auto-detected, never forced. CER is in %, after NFKC, lower-casing and removing
  punctuation. Brackets show the synthetic clip.
- **LID column:** how many clips had the right language detected.

| Language | faster-whisper large-v3-turbo | faster-whisper large-v3 | Qwen3-ASR 1.7B |
|---|---|---|---|
| Arabic (ar) | 3.8 [1.7], LID 9/9 | 3.9 [0.0], 9/9 | 4.2 [1.7], 9/9 |
| English (en) | 2.2 [0.0], 9/9 | 2.0 [0.0], 9/9 | 1.9 [0.0], 9/9 |
| Spanish (es) | 0.4 [0.9], 9/9 | 0.4 [0.0], 9/9 | 0.6 [0.0], 9/9 |
| Persian (fa) | 5.6, 8/8 | 5.8, 8/8 | 8.8, 8/8 |
| Hebrew (he) | 9.2 [0.0], 9/9 | 7.8 [0.0], 9/9 | **40.6** [13.2], 8/9 |
| Hindi (hi) | 32.6 [7.7], 7/9 (≈ 9 without the 2 script mix-ups) | 20.7 [6.9], 8/9 (≈ 9 without the 1 script mix-up) | **7.9** [3.1], 9/9 |
| Indonesian (id) | 2.0 [0.0], 9/9 | 0.3 [0.0], 9/9 | 0.5 [0.0], 9/9 |
| Japanese (ja) | 6.4 [1.9], 9/9 | 5.1 [3.9], 9/9 | 5.5 [6.8], 9/9 |
| Korean (ko) | 1.7 [2.0], 9/9 | 2.0 [2.0], 9/9 | 1.7 [2.0], 9/9 |
| Polish (pl) | 3.1 [1.0], 9/9 | 3.5 [0.0], 9/9 | 8.7 [0.0], 9/9 |
| Russian (ru) | 0.3 [0.7], 9/9 | 0.3 [0.7], 9/9 | 0.4 [0.7], 9/9 |
| Thai (th) | 13.5 [0.0], 9/9 | 9.4 [0.0], 9/9 | 6.1 [0.0], 9/9 |
| Turkish (tr) | 3.3 [0.6], 9/9 | 2.9 [0.0], 9/9 | 2.3 [0.0], 9/9 |
| Ukrainian (uk) | 3.6 [0.0], 9/9 | 1.3 [0.0], 9/9 | **48.0** [0.9], **3/9** (heard as ru or cs) |
| Urdu (ur) | **7.4**, **8/8** | 43.2, 5/8 (3 heard as hi; ≈ 8 on the other 5) | **105**, **0/8** (not supported; written as Hindi) |
| Vietnamese (vi) | 3.4 [0.0], 9/9 | 1.6 [0.0], 9/9 | 3.6 [2.8], 9/9 |

| Run | Peak VRAM | Speed (processing ÷ audio length) | First load* | Mixed EN→JA clip | No-speech clip |
|---|---|---|---|---|---|
| faster-whisper large-v3-turbo | **1.6 GB** | **0.15** (≈ 7× faster than real time; worst clip 0.28) | 251 s | **lost the Japanese half** | empty |
| faster-whisper large-v3 | 4.9 GB | 0.39 (worst clip 2.3) | 249 s | lost the English half | empty |
| Qwen3-ASR 1.7B + aligner | 11.1 GB | **5.95** (≈ 6× *slower* than real time; worst clip 16) | 497 s | lost the Japanese half | empty |

\* The first load includes downloading the model. Warm load time is measured in step 2.

Findings:

- **turbo is the best fit for the ASR GPU.** It is within about 1–2 CER points of large-v3 on most languages,
  better on Urdu (7.4 vs 43), uses a third of the VRAM, and is 2.6× faster.
  - large-v3 is clearly better on Thai (9.4 vs 13.5), Hindi, Ukrainian, Vietnamese and Indonesian (1–4 points).
- **Hindi and Urdu share most of their spoken language but use different scripts.** Whisper sometimes labels
  one as the other and writes correct words in the wrong script, which scores about 100% CER on that clip.
  This needs a guard (see [Language and speech detection](#language-and-speech-detection)).
- **Qwen3-ASR is not usable on Pascal.** It runs 6× slower than real time and fills the whole 11 GB card. It
  also does not cover Urdu and mixes Ukrainian up with Russian and Czech.
  - It is the best of the three on Hindi and Thai. On a newer GPU in bf16 it would be much faster, but its
    coverage gaps stay.
- **Mixed-language audio fails in every engine**, each dropping one language. That confirms our own split
  step is needed.
- **No-speech:** every engine returned empty text. The speechless flag still comes from the VAD speech ratio.
- **Word timestamps:** faster-whisper returned them for every clip. Qwen's aligner also returned timestamps for
  languages outside its 11 listed ones (ar, tr, ur…); their accuracy was not checked.
- **Torch on Pascal:** torch 2.7.1 cu126 lists sm_60 but not sm_61, and still ran on the 1080 Ti (sm_61 runs
  sm_60 code). Any future PyTorch-based stage should check this per image.

Not measured:

- **Meta Omnilingual ASR:** its image needs a compiler for `kenlm`. It would only matter for languages
  Whisper does not know, since Whisper already does well on all those asked for. It also needs the language
  given up front.
- **A run on the RTX 3060:** only Qwen in bf16 would change, and Qwen's coverage gaps rule it out anyway.

## Platform subtitles vs. ASR

The #21 bundle may hold subtitle tracks, each marked `manual` (uploaded) or `automatic` (platform ASR).

| Track | Use it as the source text? |
|---|---|
| Manual, in the spoken language, passes the checks below | **Yes** (default). ASR is skipped; VAD still runs for the speech ratio. |
| Manual, in another language (e.g. a creator's own `ja` or `en` translation) | Not as the source text. Kept and passed to #8 as a reference; a creator-made `ja` track can replace machine translation there. |
| Automatic (YouTube auto-captions, etc.) | **No** by default: no punctuation, rolling duplicate lines in VTT, quality varies. Our ASR is better. Used only if ASR fails on every device. |
| Auto-translated (YouTube `tlang`) | Never. |

Quality checks on a manual track (all must pass; otherwise run ASR and record the reason):

1. **Language match:** the track's language code equals the spoken language from language ID on VAD speech
   windows (one detect pass, a few seconds). The script of the text must also match (e.g. kana/kanji for `ja`).
2. **Coverage:** cues cover at least 60% of the VAD speech time, and no speech stretch over 20 s lacks a cue.
3. **Timing:** the first cue starts within ±2 s of the first speech onset (catches tracks for another cut of the video).
4. **Sanity:** reading speed at most 25 characters per second (CJK) or 30 (others); not mostly `[Music]`/`♪` tags; no cue longer than 15 s.

Platform tracks have cue timing only, no word timing. The output marks `source: "platform_manual"` and
`words: null`; #8 then splits lines by characters within each cue. A config switch,
`asr.platform_subtitles: prefer_manual | never`, lets the owner always run ASR.

## Segmentation

Two layers come out of ASR, both built from word timestamps (not from Whisper's segments):

- **Sentences: the translation units for #8.** Translating whole sentences gives much better Japanese than translating
  display fragments. A sentence ends at sentence-final punctuation (`. ? ! 。 ？ ！` and equivalents), or at a
  pause of 1.0 s or more, or when it reaches 30 s.
- **Cues: the display units for the source SRT/VTT.** These are a readable reference and a fallback. #8 builds
  the Japanese lines from sentences plus word times, not from these cues. Rules:
  - A sentence that does not fit one cue is cut, preferably after a comma or clause punctuation, or at a pause
    of 0.4 s or more.
  - Max 7 s per cue; at most 2 lines of 42 characters (Latin, Cyrillic, etc.) or 2 × 20 (CJK).
  - Min 0.8 s per cue: a shorter cue is merged with its neighbour if the result fits the limits, even across a
    sentence boundary (so a cue lists the sentences it holds).
  - Never cut inside a word. For CJK, Whisper's "words" are tokens; the cut goes after the token that ends a clause.
  - Cues may not overlap. A gap shorter than 0.2 s is closed by extending the earlier cue.

Why this suits Japanese: Japanese word order differs, so a Japanese line cannot map one-to-one onto a source
fragment. #8 translates a sentence, then spreads its Japanese lines over the sentence's time span, using word
times to place the breaks (for example at the source words that start each clause) under its 16-character,
2-line rules.

## Output formats

Per job, under `<job>/asr/`:

- `source.srt` and `source.vtt`: cues as above.
- `transcript.json` (schema version 1):

```json
{
  "schema": 1,
  "source": "asr",
  "language": "ja", "language_confidence": 0.99, "language_windows": [{"start": 0.0, "end": 30.0, "language": "ja", "p": 0.99}],
  "speechless": false, "speech_ratio": 0.83,
  "model": "large-v3-turbo", "device": "gpu2", "compute_type": "int8",
  "sentences": [{"id": 0, "start": 0.0, "end": 2.4, "text": "...", "language": "ja", "words": [0, 5]}],
  "words": [{"start": 0.0, "end": 0.32, "word": "...", "probability": 0.97}],
  "cues": [{"start": 0.0, "end": 2.4, "text": "...", "words": [0, 5], "sentences": [0]}],
  "reference_tracks": [{"lang": "en", "file": "subtitles/en.manual.vtt"}],
  "warnings": [],
  "timings": {"decode_sec": 0.4, "vad_sec": 0.2, "load_sec": 3.1, "language_sec": 0.5, "transcribe_sec": 12.0}
}
```

`sentences[].words` and `cues[].words` are half-open index ranges into `words`. `reference_tracks` lists uploaded
tracks in other languages (e.g. the creator's own Japanese) for #8. Per-sentence `language` covers mixed-language
input. For platform subtitles, `source` is `platform_manual` or `platform_auto`, `words` is `null`, cues come from
the track, and sentences index cues through `sentences[].cues` instead of `words`.

## Language and speech detection

- Reuse #5: VAD speech ratio for `speechless`. Language ID now runs on every 10 s chunk of speech-only audio
  (at most 60 per clip; chunks in between take the nearest result), weighted by speech time.
- **New: mixed-language handling.** Keep each chunk's language result. Neighbouring chunks with the same
  language form runs; a run counts when it has at least 10 s of speech, 15% of all speech, and p ≥ 0.5.
  With more than one run, each boundary is refined: language ID on 3 s windows, 1 s apart, over the two chunks at
  the boundary; the cut goes midway between the last window of one language and the next, then to a pause within
  1 s (fine VAD). Each part is transcribed with its language forced. Add a `mixed_language` warning, and fill
  `language` per sentence. The top-level `language` is the one covering the most speech time. This avoids both
  failures above: dropped speech and silent translation.
  - Built and checked on the trial's mixed clip (15.5 s English, then 20 s Japanese, TTS with no pause at the
    switch; `small` on CPU): with 30 s chunks the English part was never detected. With the above, the cut lands
    at 16.2 s; both parts are transcribed, and only the first Japanese word before the cut is lost. A switch with
    no pause can lose up to about a second of speech; real speakers usually pause there.
  - Cost: about 20 extra language-ID calls per switch, a few seconds on GPU (about 25 s with `small` on CPU).
- **New: Hindi/Urdu script guard.** Spoken Hindi and Urdu are very close, and Whisper sometimes picks the
  wrong one, which makes it write the right words in the wrong script (GPU trial: 2 of 9 Hindi clips with turbo).
  - When the detected language is `hi` or `ur`, the service checks the other one's probability. If it is
    within 0.3, the service looks for a tie-breaker, in this order: the platform subtitle track's language;
    letters in the title and description (Devanagari or Arabic script); then `asr.hi_ur_default` (default `ur`).
  - It then forces that language and adds a `script_ambiguous` warning.
  - The same pattern extends to other near-twins if trials show them (e.g. Serbian/Croatian).
- A forced `language` from the request skips detection, as in #5.

## Model size and placement

- GPU: `large-v3-turbo` int8: **1.6 GB peak VRAM and ≈ 7× faster than real time on a GTX 1080 Ti** (measured).
  It fits any card in the `placement.asr` list, even next to another model.
  `large-v3` (4.9 GB, ≈ 2.5× faster than real time) is a config change (`models.asr`) for users who mostly need Thai, Hindi or Vietnamese.
- CPU fallback: `small` int8 by default. It is configurable, e.g. `medium` if a slower but better CPU run is acceptable.
- Device order comes from `placement.asr` with fallback down the list, then CPU (reuse `lss.asr.devices`).
  The model can change with the device: the config gets `models.asr_cpu` next to `models.asr`.
- Weights are read from the mounted models volume; the service never downloads them on its own.

## Recommendation

**Option A: faster-whisper `large-v3-turbo` int8 on GPU, `small` int8 on CPU.** Around it, our own code adds
sentence/cue segmentation, the mixed-language split and the Hindi/Urdu script guard. Manual platform subtitles
are used first when they pass the checks.

- **Every language asked for works.** On real speech it scores under 10% CER on 14 of 16 languages, including
  Turkish 3.3, Arabic 3.8, Russian 0.3 and Urdu 7.4. Hindi is about 9 once the script guard is in. Thai, at
  13.5, is the weakest.
- **It fits the hardware.** It uses 1.6 GB of VRAM and runs about 7× faster than real time on the Pascal ASR card.
  The image stays small, with no PyTorch.
- **It reuses the #5 code as is:** placement fallback, UUID pinning, VAD, language windows.
- **Whisper's word timing is good enough** for cutting cues, and #8 re-times the Japanese lines over sentence spans anyway.
- **No further trial is needed before building:**
  - Omnilingual only adds languages Whisper doesn't know, needs the language given up front, and needs an image fix.
  - A 3060 pass would only speed up Qwen, which is ruled out by its coverage.
- If a language turns out weak on real videos, `models.asr: large-v3` is a config switch. It's 1–4 points
  better on Thai, Hindi, Ukrainian and Vietnamese, but uses 3× the VRAM.

## Choice

**Owner's choice (2026-12-12): A.** faster-whisper `large-v3-turbo` int8 on GPU and `small` int8 on CPU, with our own
segmentation, mixed-language split and Hindi/Urdu script guard. Manual platform subtitles are used first when they pass the checks.

Options that were offered:

- **A (recommended):** faster-whisper turbo on GPU and small on CPU, with our segmentation, mixed-language split
  and Hindi/Urdu guard. Manual platform subtitles are used first.
- **B:** as A, but `large-v3` on GPU: 1–4 points better on th/hi/uk/vi/id, worse Urdu detection, 4.9 GB VRAM, 2.6× slower.
- **C:** A, but first fix and run Omnilingual ASR (and/or a 3060 pass) before deciding. Not recommended: it delays
  the build and cannot change the choice for the languages asked about.
- **D:** A, but always run ASR and ignore platform subtitles.
