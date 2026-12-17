# Restoring the spoken sentence

The subs stage (`lss.subs.stage`) restores every spoken sentence once, translates its display pieces, and puts them
where the viewer already looks. It runs for jobs that have `ocr/ocr.json`; a job without it keeps the old per-cue path.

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
| d | printed text with no sentence (note, narration, title) | its own time | its own anchor; translated only if shown **more than** `translate.unpaired_min_sec` (default 3.0 s), else blur only |

An *anchor* is the centre of a printed line's box. If a clip has no anchor at all a sentence goes to the bottom
(`anchor_source: no_speech_anchor`). Blur is unchanged: every stored line is blurred (OCR minimum of still frames).

## 4. Records

`subs/cues.json`: `restore` (rows: heard, restored, fixes, status), `placements[]` (one per piece: `case`,
`anchor_uv`, `donors`, `members`, window, boxes), `burned_in[]` entries with `reason: speech` (consumed by a sentence)
or `unpaired_too_short`. `timings.restore_sec`.

## 5. Replay on saved samples

`bench/restore/replay.py` runs the stage on folders with `ocr.json` (+ `transcript.json`) and writes
`restore-table.md` per sample and `restored-sentences.md` (needs `LSS_LLM_TEXT_URL`, plus `LSS_STRATA_API_KEY` for the
Strata text slot; without them the heard text is used).

## 6. Overlap, moving boxes, defaults

- A translation starts with the voice, stays at least 1 s and ends with the later of the speech and the printed text.
- The owner requires extensions to end when the next translation starts; real voice overlap of at most two seconds
  replaces the older text, while longer overlap stacks vertically. The measured collision resolver is still pending.
- A moving printed box gives one average position for speech placed on it (rule b).
- A sentence with no printed text anywhere in the clip is centred at `translate.speech_default_y` (0.72 of the height).
- Speech already in the output language is only blurred.
- Restore runs in batches of 4 sentences, one retry per batch. The text slot sometimes returns a cut-off answer for a
  request that works when repeated; the budget is not the cause.

## 7. Display pieces

After restoration, a parent with owned print is cut once per caption block; its claims remain attached through
translation and placement. The restored tokens are assigned in order, including corrections and repetitions. Without
print, `lss.asr.segment.build_cues` uses punctuation, pauses, length and duration. A split piece carries the complete
restored sentence as translation context. `placements[]` records `parent_id`, sequential `sentence_id`, ordinal,
word span, state keys and members. Sample 03 has five printed-caption pieces; its no-print control has three.
