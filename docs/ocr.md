# Text in the picture (ocr stage)

Burned-in subtitles and titles are found by OCR, not by the vision model. The vision model saw 3-12 frames, so it
had to guess when a text came and went, and its boxes were up to 0.2 of the frame height off. The ocr stage looks at
every frame of the clip and knows where every text is, and from which frame to which.

A translation of text that is not the speech is drawn over it, centred on the centre of the detected line, in white
with a black stroke (see [Translation over burned-in text](#translation-over-burned-in-text)); the source text is left
as it is (`plain`) or softened under the translation (`blur`, the default). Subtitles of the speech and text the
viewer reads stay as they are, and our other texts keep clear of them.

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
  `lss.subs.overlay`, `lss.subs.ass`); render.json lists it in `translated_text` and `overlay`.

The vision model only says roughly where the main subject is (`locate` stage, scene.json `subjects`).

## Translation over burned-in text

`lss.subs.overlay.plan` turns the scheduled translations into **draws**, one per line of source text and stretch of
time in which its box stays the same. The same draws are written to the ASS file, to the ffmpeg graph and to
`out/render.json` `overlay`.

| Part | Rule |
|---|---|
| Mode | `plain` or `blur`: request `captions.burned_in_mode`, else the class (`edit.subtitles.burned_in_mode`), else `blur`. Resolved once per render from the job folder. Captions off: no overlay. In `blur` the original text is still softened (below). |
| Centre | The average of the projected left/right and top/bottom edges of the line's box (the clip is scaled to cover 1080x1920 and cropped to the video area): `y = 1920 f + 80` with the 250/90 bands, `1920 f` full screen. Rounded once. Padding, even rounding and clipping the blur never move it. |
| Text | Bold, white fill, black 4-7 px stroke (8 % of the size), no shadow, no covering box and no clip. 76 px (ja) or 64 px (en) line height times the class's text size, within 52-90 / 44-76. One row, else two balanced rows, else smaller down to 44 / 38 px, else the translation is left out. At most 980 px wide and 12 px from the sides. |
| Neighbours | Texts on screen together keep 4 px apart: between two translations the room is split at the middle of their centres, a line that stays (kept, speech, false read) is never covered. Diagonal neighbours shrink the later one. Where nothing fits the draw is skipped with the reason `no_fit`; the speaker subtitle at the bottom still appears. |
| Second reads | A read shown only while a longer line is, inside that line's row box and clearly smaller (the OCR saw one word again), is part of that line: it is not drawn and takes no room. It is listed as `same_line` with `inside`. |
| Time | Frames of the clip: a boundary within 0.5 ms of a frame is that frame, otherwise the first frame at or after it. `[first, stop)` everywhere. ASS times are the floor in centiseconds of the frame time (frame 524 at 30 fps is 17.467 s in the JSON and `17.46` in ASS). Nothing is drawn after the last frame of the clip. |
| Blur | In `blur` mode every line the OCR stored is softened for its whole time, whether or not a translation is drawn on it: no exceptions (handles, addresses, corner marks, cut-off text and text in the output language too). The plan is `overlay.plan_blur`, recorded as `overlay.blur_plan` in render.json (lines, rectangles, gates); the quality check fails an unsoftened line (`overlay_blur`). The rectangle is the box plus 4 px, cut back to the middle of the gap to any neighbour, inside the picture, even edges. `crop` -> `boxblur` (two passes, radius 16 % of the height, 4-16, chroma half) -> `overlay` at the same place, gated by `gte(n,first)*lt(n,stop)` on both. All crops come from the clean canvas. A hold is added first, so no blur outlives the picture; rounded corners and libass come after. |
| Moving picture | A zoom or whip cut, punch-in, shake or freeze whose whole time meets a translation is left out (flash and everything else stay), in both modes: `render.json` `overlay.suppressed_effects`. |

### One caption, one translation

Rows of one caption (a title of two lines) are one text to translate (`lss.subs.place.group_captions`, before any
translation). Two rows belong together when they have the same kind (`title` or `subtitle`, never `scene`), are on screen
together (start and end within 0.12 s, 90 % common time), are about as tall (height ratio at most 1.8) and as wide
(60 % shared width, centres within 8 % of the frame or left edges within 4 %), sit on top of each other (vertical gap
from -0.45 x the shorter to +0.6 x the taller row) with no other text between them, and every row fits every other.
The text is sent as one id with `kind: caption` and comes back as one caption. It is centred on the union of the rows'
active boxes and drawn once; in `blur` each row is softened on its own rectangle (never the gap between them), all
rectangles of a caption or none. A row that is there a moment longer stays untouched for that moment
(`group_tail`). Texts that change over time are not joined.

### Speech on its printed subtitle

When a burned-in subtitle says what the speech says (`match_speech`), `lss.subs.place.attach_speech` completes it:

- A is the speech of that moment (one voice, one stretch without a pause longer than 0.45 s), B the printed text. They
  are aligned word by word (character by character for Japanese and the like). What B lacks and A has is added;
  what A lacks stays; a hesitation (en: ah, oh, eh, uh, um, er, hmm; ja: んー, えー, あー, えっと...; other languages in
  the table in the code) is never added; where they disagree about something (a name, a number, a negation) nothing
  is guessed and the subtitle stays as it is, the speech at the bottom. A title or scene text needs a near word-for-word
  match (0.9) and the same time.
- The result is one *matched speech* message (`kind: matched_speech`, one id, the voice of its speaker). Speech the
  printed text does not say stays for the bottom. Speech already in the output language needs no translation.
- `subs/cues.json` `placements[]` holds each message (boxes over time, printed, heard, added, ignored, coverage); its
  cues carry `placement`. The script keeps that link, and the render draws the cue on the printed subtitle: centred on
  its box, in the colour of its person (stroke black or white, whichever reads better), with the original softened in
  `blur` (the default) and left as it is in `plain`. It is not shown at the bottom as well.
- A message that cannot be drawn there (box cut off by the picture, no room, no time to read it) goes back to the
  bottom with the rest of the speech and the printed subtitle stays visible and untouched. `render.json` `placements[]`
  says `in_place` or `bottom` with the reason.

`render.json` `overlay`: `mode`, `mode_source` (`job`, `class`, `default`), `enabled`, `fps` as `[num, den]`, `canvas`,
`picture`, `draws[]` (id, line, state, piece key, source interval, clip start/end, first/stop frame, ASS centiseconds,
box, projected box, anchor, rows, `font_px`, `stroke_px`, `text_bounds` and `blur`: null in `plain`, else region, radii,
passes and gate), `skipped[]` with reasons (`speech`, `false_read`, `cut_off_or_mark`, `part_of_other`,
`no_usable_translation`, `no_fit`, `cropped`, `no_time`, `too_many_regions`, `same_line`), `skipped_counts` and `suppressed_effects[]`.
`shown[].draws` links a shown piece to its draws. The quality check (`overlay_geometry`, `overlay_blur`,
`overlay_omitted`) reads these records; its findings are pipeline faults and cause no text retry.

## Change detection

A burned-in subtitle is drawn on the same pixels in every frame it is shown, while the picture behind it moves.

| Step | What happens |
|---|---|
| Template | Of each found line: its strong edges (the glyph outlines, weaker ones for faint text) inside the detector's box, without those of a line lying across it, that also hold still in the next frame. If only a small part of the box holds still (something moving was read with it), that part is read again. |
| Every frame | The share of those pixels whose grey changed, and where the left, right, top and bottom parts of the text are now (searched 8 px around). Text that can't be found ends, even in the same box. |
| New content | A grid of the frame's still edges notices something that newly holds still where no text is followed, from the first frame. |
| Detector | On the whole frame every 0.4 s. On just the changed part (16 px around it, at the decoded size) when one of the two tests fires, at most every 0.1 s. Many or large changes: the whole frame. A box around two lines is split at the gap between them. |
| Reader | Only for a new or changed line (a box that got wider is one); a safety re-read every 2 s. Text it could not read is read again at the next full looks (2 times, then every 2 s), and a good read counts for the frames its pixels already held. A re-read with a lower score does not replace the reading when it only adds digits or marks to the words, or when the pixels have not changed (added letters too). |
| Added words | A new box beside or in a line, on its row, has the whole row read once more. Whole words added before or after are a new state of the caption, with its own template of all the words, unless the row reads worse than the line did and its pixels have not changed. |
| Runs | Pixels that hold are one run. Other pixels start a new one, and two runs are one text only when the letters are the same or whole words were added at an end. A new run is measured against the old one where their pixels match, so another cut of still text is not movement. |
| Colour | The templates compare the green channel, in which yellow and white are one. So the mean colour (R-G, B-G) of the glyph pixels is followed too: another colour ends the run and is read again. Runs of two colours are two captions, and both are stored, also when the words match: a colour that comes back starts a new caption. A block's `colour` keeps them apart in translation too. |
| Part reads | A read of a part of a caption (its first or last words) drawn where the whole caption is (to the stillness limits below) and following it with no gap is the caption when the whole is read again after it, or the missing words are read on their own inside it. Otherwise it is the next caption. |
| Times | A new line is followed back to the frame where its pixels appeared. A block is on screen from the start of its first frame to the end of its last. |

## The stillness rule

A line is stored only if it stands still. Measured in px of the frame scaled to 540x960, on every frame of the text:

| Test | Limit |
|---|---|
| Frames in a row with the same pixels | at least 3 frames of the source, at its own fps (`MIN_STILL_FRAMES` in `ocr/stage.py`, env `LSS_OCR_MIN_FRAMES` overrides it, 1 or more); the one minimum for storing, softening and translating a text |
| Centre of the line, across and down (largest minus smallest) | 3 px |
| Width and height (difference from the line's median) | 6 px |

Text that fails is **not stored at all**, not even as `scene`: a book title on a filmed cover moves with the hand and
the camera. A quiet moment of such a thing is left out too (same template, or a reading like it off the rows of the
video's captions). A caption that adds words (at either end) is judged state by state, and the words a state that
stood still added are kept, however short that state was against the others.

There is one block per line (`lines` is always 1): a two-line caption is two blocks, each with its own text, box and
times, and a translation is drawn over each line without covering the next one. The stored box is the extent of the
glyph pixels plus a few px, inside the detector's box.

## ocr/ocr.json

`fps` is the rate the clip was looked at; `frames` lists a box where it changes and every 0.2 s.

```json
{"video": "reframe/clip.mp4", "duration_sec": 17.5, "fps": 30.0,
 "blocks": [{"id": 1, "start": 0.1, "end": 1.7, "text": "hey guys, do you have room for one more?",
             "script": "Latn", "lang": null, "confidence": 0.99, "kind": "subtitle", "lines": 1,
             "line_height": 0.044, "box": [0.26, 0.64, 0.74, 0.70], "colour": [-1.5, -83.5],
             "frames": [{"t": 0.2, "box": [0.26, 0.64, 0.38, 0.70]}, "..."]}],
 "models": {"det": "PP-OCRv6_det_tiny.onnx", "rec": "PP-OCRv6_rec_small.onnx", "rec_ko": "korean_PP-OCRv5_rec_mobile.onnx"},
 "stats": {"frames": 524, "boxes": 272, "recognised": 103, "detections": 90}, "timings": {"load_sec": 1.2, "total_sec": 12.4}}
```

Times are clip seconds, boxes fractions (0-1) of the frame: left, top, right, bottom. `colour` is the mean
(R-G, B-G) of the glyph pixels. `lang` is a guess from the
script (Hangul -> ko, kana -> ja, Han only -> zh); Latin text gets the speech language in the subs stage. The file
is in its own folder (not scene/): the scene stage, which runs at the same time, may replace the whole scene/ folder
with a copy from another job on the same source.

## Debug: why a text is missing

`LSS_OCR_DEBUG=1` (off by default) also writes `<job>/ocr/ocr-debug.json`: `fps`, `min_still_frames` and `decisions[]`,
in the order they were made (first the frame-by-frame reading, then the grouping into blocks). `ocr.json` is the same
with it on or off; nothing extra is read and no pixels are kept. Boxes are px of the frame as looked at in the reading
part and fractions of it in the grouping part; `run` numbers one template and links the two.

| `event` | What it records |
|---|---|
| `scan`, `changed`, `split` | each look (`full`, `part`, `recheck`) and its boxes, also when empty; changed and new regions |
| `read` | every recognition: why, box, text, score, `readable` |
| `reuse`, `merged`, `dropped` | an old reading used again (`age`, `run`), a read folded into another (`winner`, `into`), and everything rejected or superseded with its `reason` |
| `new template`, `measured as before`, `recoloured`, `template lost` | the runs and their colour |
| `split` | also: why two captions were kept apart |
| `state` | each state of a caption: `verdict`, longest `stretch` against `need`, centre span and size deviation in x and y with the frame of each extreme, `run_changes` |
| `text`, `kept` | the reading chosen and the final blocks |

To tell why a text is not in `ocr.json`, look at the decisions around its time:

- **Missed by the detector:** no `scan` there has a box at its place.
- **Read badly:** there is a box, and its `read` has `readable: false` (then `dropped` / `unreadable`), or only `reuse`
  of an older reading.
- **Read but not stored:** there is a readable `read`, and a `state` with a `rejected: ...` verdict (moves, reads like a
  moving text, too brief) or a later `dropped` with its filter.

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
size. Median of three runs in the orchestrator image limited to 2 CPUs: 8-18 s clips in 5-12 s, a 56 s clip in 41 s
(sampling at 5 fps, as before, took 25 s and missed short words). The budget of 30 s for a 60 s clip is **not met** for
long clips with much changing text.

## Limits

- Text that moves is not stored, so an animated caption (flying in, bouncing, scaling) is covered only while it holds
  still, and one that never does is not translated.
- A thing held within the limits above for the minimum of still frames with text on it (a label, a cover lying still) passes as still text.
- A moving word crossing a caption can be read into it for the time they overlap.
- Small single words are not seen by the detector on the whole frame; they are found only where the pixel tests notice
  something new or changed.
- Picture effects (punch-ins, shakes) move the burned-in text a little; the zones are those of the unmoved frame.
- A title shown for the whole clip keeps its translation on it for the whole clip.
