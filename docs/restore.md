# Restoring the spoken sentence

The subs stage (`lss.subs.stage`) restores every spoken sentence once, translates its display pieces, and puts them
where the viewer already looks. It runs for jobs that have `ocr/ocr.json`; a job without it keeps the old per-cue path.

## Current flow

```mermaid
flowchart TD
    A[ASR transcript + OCR text blocks] --> B{ocr/ocr.json present?}
    B -- No --> LEG[Legacy per-cue path\nforeign speech -> translate -> build_cues -> render]
    B -- Yes --> C[Group OCR rows into caption views]
    C --> D[Pair captions to ASR sentences\nword/time evidence; one owner per caption]
    D --> F[Restore complete spoken sentence\nASR words + owned print; fallback to heard text]
    F --> G[Source split\nsource punctuation, pauses and line rules]
    G --> H[Translate each subtitle source piece\nfull restored sentence is context\nmatched caption links persist]
    H --> I{Japanese target\nand punctuation parts?}
    I -- No --> J[Keep piece clock and text]
    I -- Yes --> K[Split at Japanese punctuation\n、 。; retain punctuation]
    K --> L[Allocate source-piece duration\nby part character counts, in order]
    L --> M[MinA = min(piece duration, 1 second)\ncombine short parts with next;\nshort final part with previous]
    M --> N[Groups cover only the source-piece duration\ncaption links remain attached]
    J --> O[Place speech translation]
    N --> O
    O --> P{Printed-caption placement case?}
    P -- a/b: owned print --> PA[Use linked caption anchors/boxes\nwith speech/print window rules]
    P -- c: no printed subtitle --> PC[Use voice time\nand default/nearby speech anchors]
    PA --> Q[Build locked cues + placement records]
    PC --> Q
    Q --> S[Combine speech cues and visible OCR text\nmatched blocks stay claimed; no duplicate translation]
    S --> T[Apply layout zones and render ASS/SRT]
```

The order is intentional: printed-caption links survive source and Japanese display splits, so their anchors still
drive placement. Japanese parts are allocated the source piece's clock by character count, and MinA groups short parts.
The current placement code can extend a resulting cue beyond its allocated end. Source punctuation, pauses and line rules determine the source split; printed-caption links remain attached. The translation flow above is for subtitle work only. Speech already in
the output language is blurred rather than drawn again. Unmatched OCR text is independent of speech: it is translated
only when visible for more than the configurable `translate.unpaired_min_sec` threshold (default 3 seconds); shorter
readings are blur-only.

## OCR blur and independent on-screen text

Blur is a separate overlay flow, not a caption or subtitle translation step:

```mermaid
flowchart TD
    A[Every stored OCR line] --> B{Blur mode?}
    B -- No --> C[No OCR blur region]
    B -- Yes --> D[Blur that line's stored box]
    D --> E[Keep the blur for the line's full stored time\nfrom first frame through stop frame]
    E --> F[Render blur beneath any overlay text]
```

Every stored OCR line is included in blur mode, including lines that are matched to speech, already readable in the
target language, kept as a mark/false read, or too short to translate. Independent OCR text may also get its own
translation when it exceeds the configurable threshold; that decision does not change the blur interval.

## 1. Pair printed lines with sentences (`lss.subs.restore.pair`)

- Sentences come from the ASR (`sentences` + `words`, clip time, voice id, word probabilities); a sentence is never cut.
- Printed *subtitle* lines are grouped into captions (`place.group_captions`, independent of the target language).
  Titles, scene text, `POV ...` labels, `*finger*`/`[music]` notes and `Narrator:` headings are never speech.
- A caption is a candidate for a sentence when they overlap by at least 30% of the shorter of the two times.
- Words are aligned in order (exact, joined/split words, close spellings ≥ 0.80, one article swap). A word may only match
  a spoken word that is in the caption's time (±0.25 s). A caption is accepted when one word matches exactly, or 70% of
  its words are supported with two hits (one exact).
- One owner per indivisible caption, ranked first by actual overlap with the sentence. A complete ordered shared
  caption can be partitioned between sentences and speakers; each participant keeps its voice clock.
- Unmatched OCR readings are independent print, not speech evidence or anchors. They remain available for blur and
  the rule-d duration gate.

## 2. Restore (`lss.subs.restore.restore`)

The text model receives batches of up to four parents with print evidence (`SYSTEM`/`USER` in the module). The speech
gives the words; print can fix a misheard word (`snuffing` → `stuffing`). Notes, titles and unmatched readings are
ignored. Every answer is checked against the input, including heard word order and repetitions. One retry per batch; a
row that stays wrong, a missing model or a failed call fall back to the heard sentence. The result is cached in
`subs/restore.json` (key: prompt version + input), so QA reruns do not call the model again.

## 3. Where and when the translation goes (`lss.subs.anchor`)

| rule | when | window | position |
|---|---|---|---|
| a | the printed subtitle has fewer words or is shorter than 75% of the voice time | from the voice start to the later of the voice end and the end of the printed text (at least 1 s) | mean of the anchors of its related printed lines |
| b | one caption says every word of the restored sentence and lasts ≥ 75% of the voice time | that caption's time | centre of that caption (follows a moving box) |
| c | no printed subtitle | voice time | mean of the same voice's last 3 and next 3 anchors (a/b only), anyone's if the voice has none |
| d | printed text with no sentence (note, narration, title) | its own time | allocated target: independent on-screen translation only when shown **more than** configurable `translate.unpaired_min_sec` (default 3.0 s); actual placement: its own anchor; otherwise blur only |

An *anchor* is the centre of a printed line's box. If a clip has no anchor at all a sentence's allocated target falls
back to the bottom (`anchor_source: no_speech_anchor`). The actual placement is the resolved anchor/zone used for the
draw. Blur is unchanged: every stored line is blurred (OCR minimum of still frames).

## 4. Records

`subs/cues.json`: `restore` (rows: heard, restored, fixes, status), `placements[]` (one per piece: `case`,
`anchor_uv`, `donors`, `members`, window, boxes), `burned_in[]` entries with `reason: speech` (consumed by a sentence)
or `unpaired_too_short`. `timings.restore_sec`.

## 5. Replay on saved samples

`bench/restore/replay.py` runs the stage on folders with `ocr.json` (+ `transcript.json`) and writes
`restore-table.md` per sample and `restored-sentences.md` (needs `LSS_LLM_TEXT_URL`, plus `LSS_STRATA_API_KEY` for the
Strata text slot; without them the heard text is used).

## 6. Overlap, moving boxes, defaults

- Placement can extend a speech translation to 1 s or the end of its printed text. This may extend beyond the allocated Japanese-part time.
- The owner requires extensions to end when the next translation starts; real voice overlap of at most two seconds
  replaces the older text, while longer overlap stacks vertically. The measured collision resolver is still pending.
- A moving printed box gives one average actual position for speech placed on it (rule b); the allocated target remains
  the linked caption anchor/box window.
- A sentence with no printed text anywhere in the clip is centred at `translate.speech_default_y` (0.72 of the height).
- Speech already in the output language is only blurred.
- Restore runs in batches of 4 sentences, one retry per batch. The text slot sometimes returns a cut-off answer for a
  request that works when repeated; the budget is not the cause.

## 7. Display pieces

After restoration, `lss.asr.segment.build_cues` splits the source by punctuation, pauses, length and duration.
Caption claims remain attached through translation and placement. Each source piece carries the full restored sentence
as translation context. Japanese parts are allocated by character count and short parts are grouped using MinA.
`placements[]` records parent ID, sentence ID, ordinal, word span, state keys and members.
