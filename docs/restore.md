# Restoring the spoken sentence

The subs stage (`lss.subs.stage`) restores every spoken sentence once, translates it once, and puts the translation
where the viewer already looks. It runs for jobs that have `ocr/ocr.json`; a job without it keeps the old per-cue path.

## 1. Pair printed lines with sentences (`lss.subs.restore.pair`)

- Sentences come from the ASR (`sentences` + `words`, clip time, voice id, word probabilities); a sentence is never cut.
- Printed *subtitle* lines are grouped into captions (`place.group_captions`, independent of the target language).
  Titles, scene text, `POV ...` labels, `*finger*`/`[music]` notes and `Narrator:` headings are never speech.
- A caption is a candidate for a sentence when they overlap by at least 30% of the shorter of the two times.
- Words are aligned in order (exact, joined/split words, close spellings ≥ 0.80, one article swap). A word may only match
  a spoken word that is in the caption's time (±0.25 s). A caption is accepted when one word matches exactly, or 70% of
  its words are supported with two hits (one exact).
- One owner per caption (best coverage, exact hits, time fit). A caption that carries two consecutive sentences
  (`DAMMIT HE GOT ME`) is split between them at the middle of the silence between the voices.
- A chain of 2–4 unclaimed one-word garbled readings right after a match, inside the sentence's time, is *weak*
  evidence: it gives geometry (the anchor) and alternative readings, never words.

## 2. Restore (`lss.subs.restore.restore`)

One text-model call for the whole video (`SYSTEM`/`USER` in the module, JSON schema with the input ids). The speech
gives the words; print fixes a misheard word (`snuffing` → `stuffing`) and the speech fills what print left out
(`feminin / feminisi / femiman` → `in a man`). Notes, titles and narration are ignored. Every answer is checked against the
input (ids, quoted spans, no word nobody said or printed, no heard word dropped without an OCR fix). One full retry; a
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

`subs/cues.json`: `restore` (rows: heard, restored, fixes, status), `placements[]` (one per sentence: `case`,
`anchor_uv`, `donors`, `members`, window, boxes), `burned_in[]` entries with `reason: speech` (consumed by a sentence)
or `unpaired_too_short`. `timings.restore_sec`.

## 5. Replay on saved samples

`bench/restore/replay.py` runs the stage on folders with `ocr.json` (+ `transcript.json`) and writes
`restore-table.md` per sample and `restored-sentences.md` (needs `LSS_LLM_TEXT_URL`, plus `LSS_STRATA_API_KEY` for the
Strata text slot; without them the heard text is used).

## 6. Overlap, moving boxes, defaults

- A translation starts with the voice, stays at least 1 s and ends with the later of the speech and the printed text.
- Nothing replaces anything. If a translation would overlap one still on screen, the earlier stays centred and the later
  is drawn right next to it (right, else left, smaller if needed), measured in the render with the real drawn size
  (`lss.subs.overlay.plan`, `shifted` in render.json). The same covers two speakers in one printed caption. The stage
  estimates the same thing (`lss.subs.anchor.mark_shifted`) so that shifted placements are never anchors for rule c.
- A moving printed box gives one average position for speech placed on it (rule b).
- A sentence with no printed text anywhere in the clip is centred at `translate.speech_default_y` (0.72 of the height).
- Speech already in the output language is only blurred.
- Restore runs in batches of 4 sentences, one retry per batch. The text slot sometimes returns a cut-off answer for a
  request that works when repeated; the budget is not the cause.

## 7. Display pieces

After the restore, each restored sentence is cut into display pieces at the places of the old ASR cues
(`lss.subs.pieces`, rules of `lss.asr.segment.build_cues`: clause punctuation or a pause of 0.4 s or more, at most 2
lines and 7 s, pieces under 0.8 s merged). The restored words get the times of the heard words they match (the others
are spread between their neighbours); each heard word goes to the piece that holds its time. A piece is then paired
with the printed lines, translated (the whole restored sentence goes along as `whole_sentence` context), placed by
rules a-d on its own and drawn on its own. A sentence that fits one cue stays one piece. `placements[]` names the
sentence of a piece in `parent_id`; `sentence_id` is the piece. Sample 03 (one 17 s sentence) gives 3 pieces.
