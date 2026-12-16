# Text in the picture (ocr stage)

Burned-in subtitles and titles are found by OCR, not by the vision model. The vision model saw 3-12 frames, so it
had to guess when a text came and went, and its boxes were up to 0.2 of the frame height off. The ocr stage looks at
every frame of the clip and knows where every text is, and from which frame to which.

Burned-in text is never blurred (owner decision 2026-12-16). A translation of text that is not the speech is drawn on
top of it in an opaque box; subtitles of the speech and text the viewer reads stay as they are, and our other texts
keep clear of them.

## Pipeline

```
reframe/clip.mp4 --ocr--> ocr/ocr.json --subs--> subs/cues.json `burned_in` --render--> zones + translations in place
```

- **ocr** (orchestrator process, CPU, lane `ocr`; after reframe, next to scene). `lss.ocr.run_ocr` decodes the clip
  at its own frame rate (at most 60 fps, 540 px wide) and follows the text found so far with cheap pixel tests
  (`lss.ocr.change`, below). `lss.ocr.track` follows each line from frame to frame (a caption shown word by word, or
  wiped off, stays one block), drops what does not stand still, and sorts the rest: `subtitle` / `title` (overlay text
  an editor put on the video) or `scene` (still text that is part of the picture: signs, labels, a watermark in a
  corner). A failure is a warning: the video is made, with the burned-in text left as it is.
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

## Change detection

A burned-in subtitle is drawn on the same pixels in every frame it is shown, while the picture behind it moves.

| Step | What happens |
|---|---|
| Template | Of each found line: its strong edges (the glyph outlines, weaker ones for faint text) inside the detector's box, without those of a line lying across it, that also hold still in the next frame. If only a small part of the box holds still (something moving was read with it), that part is read again. |
| Every frame | The share of those pixels whose grey changed, and where the left, right, top and bottom parts of the text are now (searched 8 px around). Text that can't be found ends, even in the same box. |
| New content | A grid of the frame's still edges notices something that newly holds still where no text is followed, from the first frame. |
| Detector | On the whole frame every 0.4 s. On just the changed part (16 px around it, at the decoded size) when one of the two tests fires, at most every 0.1 s. Many or large changes: the whole frame. A box around two lines is split at the gap between them. |
| Reader | Only for a new or changed line; a safety re-read every 2 s. |
| Runs | Pixels that hold are one run. Other pixels start a new one, and two runs are one text only when the letters are the same or words were added at the end. |
| Times | A new line is followed back to the frame where its pixels appeared. A block is on screen from the start of its first frame to the end of its last. |

## The stillness rule

A line is stored only if it stands still. Measured in px of the frame scaled to 540x960, on every frame of the text:

| Test | Limit |
|---|---|
| Frames in a row with the same pixels | at least 0.15 s: 5 at 30 fps, 9 at 60 |
| Centre of the line, across and down (largest minus smallest) | 3 px |
| Width and height (difference from the line's median) | 6 px |

Text that fails is **not stored at all**, not even as `scene`: a book title on a filmed cover moves with the hand and
the camera. A quiet moment of such a thing is left out too (same template, or a reading like it off the rows of the
video's captions). A caption that adds words is judged state by state.

There is one block per line (`lines` is always 1): a two-line caption is two blocks, each with its own text, box and
times, and a translation is drawn over each line without covering the next one. The stored box is the extent of the
glyph pixels plus a few px, inside the detector's box.

## ocr/ocr.json

`fps` is the rate the clip was looked at; `frames` lists a box where it changes and every 0.2 s.

```json
{"video": "reframe/clip.mp4", "duration_sec": 17.5, "fps": 30.0,
 "blocks": [{"id": 1, "start": 0.1, "end": 1.7, "text": "hey guys, do you have room for one more?",
             "script": "Latn", "lang": null, "confidence": 0.99, "kind": "subtitle", "lines": 1,
             "line_height": 0.044, "box": [0.26, 0.64, 0.74, 0.70],
             "frames": [{"t": 0.2, "box": [0.26, 0.64, 0.38, 0.70]}, "..."]}],
 "models": {"det": "PP-OCRv6_det_tiny.onnx", "rec": "PP-OCRv6_rec_small.onnx", "rec_ko": "korean_PP-OCRv5_rec_mobile.onnx"},
 "stats": {"frames": 524, "boxes": 272, "recognised": 103, "detections": 90}, "timings": {"load_sec": 1.2, "total_sec": 12.4}}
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

Detector input at most 480 px (640 found the same subtitle lines, slower); a changed part is looked at at the decoded
size. Median of three runs in the orchestrator image limited to 2 CPUs: 8-18 s clips in 7-16 s, a 56 s clip in 38 s
(sampling at 5 fps, as before, took 25 s and missed short words). The budget of 30 s for a 60 s clip is **not met** for
long clips with much changing text.

## Limits

- Text that moves is not stored, so an animated caption (flying in, bouncing, scaling) is covered only while it holds
  still, and one that never does is not translated.
- A thing held within the limits above for 0.15 s with text on it (a label, a cover lying still) passes as still text.
- A moving word crossing a caption can be read into it for the time they overlap.
- Small single words are not seen by the detector on the whole frame; they are found only where the pixel tests notice
  something new or changed.
- Picture effects (punch-ins, shakes) move the burned-in text a little; the zones are those of the unmoved frame.
- A title shown for the whole clip keeps its translation on it for the whole clip.
