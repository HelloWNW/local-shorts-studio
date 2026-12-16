# Text in the picture (ocr stage)

Burned-in subtitles and titles are found by OCR, not by the vision model. The vision model saw 3-12 frames, so it
had to guess when a text came and went, and its boxes were up to 0.2 of the frame height off. The ocr stage reads the
clip at 5 frames per second and knows where every text is in each of them.

Burned-in text is never blurred (owner decision 2026-12-16). A translation of text that is not the speech is drawn on
top of it in an opaque box; subtitles of the speech and text the viewer reads stay as they are, and our other texts
keep clear of them.

## Pipeline

```
reframe/clip.mp4 --ocr--> ocr/ocr.json --subs--> subs/cues.json `burned_in` --render--> zones + translations in place
```

- **ocr** (orchestrator process, CPU, lane `ocr`; after reframe, next to scene). `lss.ocr.run_ocr` samples the clip
  at 5 fps (540 px wide), finds text boxes in every frame and recognises a line again only when its box changed or
  2 s have passed. `lss.ocr.track` joins lines under each other into blocks, follows a block from frame to frame
  (a caption shown word by word, or wiped off, stays one block) and sorts it: `subtitle` / `title` (overlay text an
  editor put on the video: it stays where it is, near the middle, not cut off by the frame edge) or `scene` (signs,
  labels, a watermark in a corner). A failure is a warning: the video is made, with the burned-in text left as it is.
- **subs** reads ocr.json. Overlay text in a script the viewer of the output language reads needs nothing (`keep`);
  the rest is translated (`translate`) in the same call as the speech, in time order, through the localized
  translation of issue #50 (`translate_lines` -> LocalLlmTranslator with the situation, or DeepL when configured).
  Text that says the same as the speech at the same time (source language, small OCR errors allowed) is not
  translated: only the speaker subtitle is shown (`matched_blocks` in cues.json and render.json). Scene text that is
  cut off by the frame or looks like a creator's mark (a handle, a web address, a corner watermark) is not covered.
- **subs and render**: each overlay text is a zone our other texts avoid for exactly its time, following its box (a
  new piece when the box grows or moves). A translation is drawn over the box itself (`lss.subs.burned.overlay_texts`,
  `lss.subs.ass`); render.json lists it in `translated_text`.

The vision model only says roughly where the main subject is (`locate` stage, scene.json `subjects`).

## ocr/ocr.json

```json
{"video": "reframe/clip.mp4", "duration_sec": 17.5, "fps": 5.0,
 "blocks": [{"id": 1, "start": 0.1, "end": 1.7, "text": "hey guys, do you have room for one more?",
             "script": "Latn", "lang": null, "confidence": 0.99, "kind": "subtitle", "lines": 1,
             "line_height": 0.044, "box": [0.26, 0.64, 0.74, 0.70],
             "frames": [{"t": 0.2, "box": [0.26, 0.64, 0.38, 0.70]}, "..."]}],
 "models": {"det": "PP-OCRv6_det_tiny.onnx", "rec": "PP-OCRv6_rec_small.onnx", "rec_ko": "korean_PP-OCRv5_rec_mobile.onnx"},
 "stats": {"frames": 88, "boxes": 159, "recognised": 55}, "timings": {"load_sec": 1.2, "total_sec": 9.0}}
```

Times are clip seconds, boxes fractions (0-1) of the frame: left, top, right, bottom. `lang` is a guess from the
script (Hangul -> ko, kana -> ja, Han only -> zh); Latin text gets the speech language in the subs stage. The file
is in its own folder (not scene/): the scene stage, which runs at the same time, may replace the whole scene/ folder
with a copy from another job on the same source.

## Engine, models, licences

| Part | Version | Licence |
|------|---------|---------|
| RapidOCR (Python package `rapidocr`) | 3.10.1 | Apache-2.0 |
| ONNX Runtime | 1.23.2 | MIT |
| OpenCV (`opencv-python-headless`) | 5.1.0.95 | Apache-2.0 |
| Detector: PP-OCRv6 det tiny (multilingual) | RapidOCR models v3.10.0, sha256 `f42c0fbd...d3f5` | Apache-2.0 (PaddleOCR) |
| Recogniser: PP-OCRv6 rec small (Chinese, Japanese, English, Latin) | in the rapidocr 3.10.1 wheel, sha256 `6f327246...4884` | Apache-2.0 (PaddleOCR) |
| Recogniser: PP-OCRv5 Korean rec mobile (when the first is unsure) | RapidOCR models v3.10.0, sha256 `cd6e2ea5...73c9b` | Apache-2.0 (PaddleOCR) |

All are fine for this MIT repository. The orchestrator image installs the exact pins of
`services/orchestrator/requirements-ocr.txt` and downloads the two models that are not in the wheel at build time
(`services/orchestrator/fetch_ocr_models.py`, sha256 checked) into `/opt/lss-ocr` (`LSS_OCR_MODELS_DIR`). Nothing is
downloaded at run time. Image growth: about 185 MB compressed (the onnxruntime and OpenCV wheels, three models).

Local use: `uv pip install -p .venv -e '.[ocr]'`, then `python services/orchestrator/fetch_ocr_models.py <dir>` and
`LSS_OCR_MODELS_DIR=<dir>`. The tests with the real models skip themselves without them.

## Cost

Detector input at most 480 px (640 found the same lines, slower), recognition only for new or moved lines.
Measured in the orchestrator image limited to 2 CPUs: 64.5 s clip in 30-31 s (about 28-29 s per minute), 17.5 s reel in
9-12 s. The budget is 30 s for a 60 s clip.

## Limits

- Text that moves with the camera is taken for part of the scene and stays; so is a single letter.
- Picture effects (punch-ins, shakes) move the burned-in text a little; the zones are those of the unmoved frame.
- A title shown for the whole clip keeps its translation on it for the whole clip.
