# Classes

A class says **which videos belong together** and **how such a video is edited**: voice, subtitle look, sound effects, background music, the frame around the video and extra prompts. `cats` is built in and holds the defaults. Creating classes is a draft feature: a new class has the status `draft` until you set it to `active`.

## From video to class

The `classify` stage runs after the transcription and before anything is cut.

1. It takes 4 to 8 frames spread over the source video, the first 1500 characters of the transcript, the title, description and uploader, and the 5 most liked comments.
2. One call to the vision model says what the video shows, which class it would need if any class could be created, how well each existing class fits, and what it decides. "None" is a normal answer. A choice with a confidence under 0.5 counts as "none" too.
3. The result is in `<job>/classify/classify.json`: `class_id`, `confidence`, `reason`, `candidates`, `classes_version`, and `expected_class` (`id`, `name`, `description`, `reason_code`) when nothing fits.
4. The class that was used is copied to `<job>/classify/class_snapshot.json`, with `effective` (its edit setup after all fallbacks) and `sounds` (the clips its sound and music choices stood for, with sha256; see [sounds.md](sounds.md)). Later stages only read this copy, so changing a class or the sound library never affects a job halfway.

`class_id` in the job request (or `lss run --class <id>`) forces a class and skips the model.

### No class fits

The job ends with the status `out_of_class`. That is not a failure: the job folder stays with the source video, and `GET /held` lists it with the reason and the expected class.

Held jobs are checked again by themselves when a class is added or changed (not when a `proposed` class is written or edited: only when it becomes `draft` or `active`). Each job remembers the class versions it was compared with, so it is checked once per change, also if the change came while the service was down. A job that now fits goes on to a finished video without a new download or transcription. To discard a held job, cancel it.

### Proposed classes

When a job is held and its `expected_class` does not exist yet, the text model writes that class in full, so that the owner starts the class editor from a sample instead of an empty form: `fit` (from `expected_class`, the reason and the post), and an edit setup (voice with a built-in reference, font, colours, frame, sound effect categories, a music mood, the four prompt texts). It is saved with `"status": "proposed"`, `"created_by": "auto"` and `"proposed_from": [job ids]`.

- A `proposed` class takes no part in classification, cannot be forced in a request or a rerun, and its changes recheck nothing. Set it to `draft` or `active` (`PATCH /classes/<id>` `{"status": "draft"}`) to use it; that rechecks the held jobs as usual.
- A second held job that expects the same class only adds its id to `proposed_from` (no new model call; nothing else in the class changes, also not the version).
- A class that exists as `draft`, `active` or `disabled` is left alone (the classify step missed it: logged). An existing file is never replaced, not even a broken one.
- The proposal runs in the orchestrator when no job is queued, with the lease of the text model's GPU, one held job at a time. A failure is logged and tried again after 15 minutes, three times at most; the job stays `out_of_class` either way.
- At most 10 proposals can wait; they do not count towards the 20 classes.
- Fields that the class model does not have yet (`frame`, `music`, sound categories before the sound library) are left out of the proposal.

`GET /classes/<id>/sample.jpg?job=<id>` is one frame of a job of the class (the middle frame `classify` sampled, centre-cropped to 9:16 and cached as `classify/sample.jpg`). Without `job`: the first of `samples`. `GET /classes/<id>` lists `samples`: up to five job ids with a frame, the jobs it was proposed for first (newest first), then held jobs that expect it, then jobs that were given it. 404 when there is none.

## Class file

`$LSS_CLASSES_DIR/<id>.json` (default `/data/classes`). Without a file for it, the built-in `cats` is used.

```json
{
  "id": "dogs",
  "name": "Dogs",
  "status": "draft",
  "version": 1,
  "fit": {
    "description": "Videos whose main subject is a dog or a puppy.",
    "include": ["dogs playing, training or failing at something"],
    "exclude": ["videos in which a dog is only seen in passing"]
  },
  "edit": {
    "voice": {"en": {"voice_caption": "A cheerful man in his thirties.", "speed": 1.2}},
    "subtitles": {"accent": "#38C6F4", "size_scale": 1.1, "burned_in_mode": "plain"},
    "sound": {"sfx": {"funny": "all", "pop": ["pop"]}, "sfx_max": 3, "duck_db": -10},
    "music": {"bgm": {"upbeat": "all", "calm": "all"}, "volume": 0.2, "duck_db": -12, "fade_sec": 1.5},
    "frame": {"background": "#1B1F3A", "corner_radius_pct": 6},
    "effects": {"cut": "flash", "punch_in": {"on": false}, "text": "pop",
                "keywords": "colour_scale", "title": "slide", "shake": false},
    "prompts": {"persona": "A proud dog dad who never admits that his dog did anything wrong."}
  }
}
```

| Field | Meaning |
|---|---|
| `id` | `a-z`, `0-9`, `-`; 2 to 32 characters; cannot change |
| `status` | `active` and `draft` classes take part in classification, `disabled` and `proposed` ones do not |
| `created_by`, `proposed_from` | `builtin`, `mcp` or `auto` (proposed by the model); the held jobs a proposal was written for. Set by the service |
| `version` | goes up with every change; set by the service |
| `fit` | what the vision model reads. `description` up to 500 characters, `include` and `exclude` up to 10 items of 120 |
| `edit.voiceover` | `full` (default) or `once`: [one spoken comment](#one-spoken-comment). A job request or a rerun can set it too (`voiceover`), which wins over the class |
| `edit.voice.<ja\|en>` | a voice as in `tts.voices` of `config.yaml`: `voice_caption`, `style_caption`, `tag`, `reference` (`cute`, `bubbly`), `seed`, `speed`. The script length follows `speed` |
| `edit.subtitles` | `font` (`Noto Sans CJK JP` or `Noto Serif CJK JP`; English uses the matching Latin font), `primary` (dialogue, narration, second title line), `outline` (outline, or the box behind a text), `accent` (first title line, reactions, key words), `size_scale` 0.6 to 1.4 (not the title) |
| `edit.sound` | `sfx`: sound-effect categories and clips, `{"<category>": ["<clip>", ...] \| "all"}` ([sounds.md](sounds.md)); a category left out is not used, `"all"` also takes clips added later. `sfx_max` 0 to 5, `sfx_volume` 0 to 2, `duck_db` -40 to 0 (the original sound under our voice) |
| `edit.music` | `bgm`: background-music categories, the same form; `{}` = no music (the default of `cats`). `volume` 0 to 1 (default 0.25), `duck_db` -40 to 0 under our voice (default -10), `fade_sec` 0 to 3 (default 1) |
| `edit.frame` | `layout`: `bands` (default: the headline in a band above the video) or `full_bleed` (the video fills the whole 9:16 canvas, no headline; the title is still used for the upload); `background` `#RRGGBB`: colour of the bands above and below the video (default `#000000`); `corner_radius_pct` 0 to 50: rounded corners of the video area, in % of its shorter side (default 0) |
| `edit.effects` | cuts and text animation, see [Effects](#effects). All optional; `cats` has the look from before effects |
| `edit.prompts` | plain text, up to 2000 characters each: `focus` (what the channel is about: its tone and point of view; goes first into the planning and writing prompts), `persona` (who comments), `highlight` (what makes a good moment), `script` (how to write), `metadata` (title, description, hashtags) |
| `edit.prompts.writer` | [Writing mode](#writing-mode), either `default` or `room` |

- Every `edit` field is optional. A missing one has the value of `cats`, including changes made to `cats`. A voice counts as one field.
- Exception: a class without `sound.sfx` gets every sfx category, also ones added later, not the choice of `cats`.
- `sound.sfx_tags` (the old list of effect names) is still read and turned into categories: `whoosh` = `transition`, `ding` = `focus`, `boing` and `laugh-short` = `funny`, `record-scratch` = `surprise`, `pop` = `pop`.
- Categories and clips a class names must be in the library (400 `class_invalid` otherwise).
- An empty prompt (`""`) means "nothing", also when `cats` has a text there.
- Prompts are added to the end of the system prompts. They set tone and taste; they do not replace our rules or the JSON format.
- Unknown keys are refused. A file that cannot be read is skipped with a log line.
- The voices of the built-in `cats` come from `config.yaml`. Changing `cats` writes a file that keeps the voices of that moment.
- There can be at most 20 classes.

## Writing mode

To try the writers' room on new jobs for one class, send this merge patch to `PATCH /classes/<id>`.

```json
{"edit": {"prompts": {"writer": "room"}}}
```

Use `"default"` to switch back or `null` to inherit the setting from `cats`. The built-in mode is `default`.
Changing `cats` affects all classes that inherit its mode. Existing jobs keep their class snapshot.

With at least two voice slots, `room` asks the text model to pick the detail that makes the joke work,
pitch three endings (callback, reversal and deadpan), compare them and write an opening for the winner.
Only the chosen ending and its setup go to the usual writer. The writer can adapt the wording to the clip.
The regular timing, joke and fact checks still apply.

Look for `room` in `narration/script.json` under `timings.llm` (one call plus at most one repair).
If the room fails, the script falls back to the default prompt and records a warning.

## Effects

Owner, 2026-12-15: cut effects, text effects and sound make a short worth watching. YouTube pays for reused clips only
when they are changed in a meaningful way (our commentary, critique, a story); clips edited together "with little or no
narrative" are not monetised. So effects underline the commentary; they never stand in for it.

| Field | Values (default first) | What happens |
|---|---|---|
| `cut` | `none`, `flash`, `zoom`, `whip`, `freeze` | at every cut of the clip and where the hook (our opening line) ends: a short white flash; the new shot starts 15 % bigger and settles in 0.35 s; a fast blurred slide; or `freeze`: the picture stops for 0.5 s where a reaction caption comes in and where the hook ends (the sound goes on, the length stays) |
| `punch_in.on`, `.scale`, `.at` | `false`; 1.0 to 1.2 (1.1); `emphasis`, `keywords`, `sfx` | a short zoom into the picture (0.25 s in, 0.4 s out) at emphasis captions, at narration lines with a key word, or at the sound effects (not transitions) |
| `text` | `none`, `pop`, `bounce`, `karaoke`, `slide` | how dialogue and our captions come in: scale pop, bounce, word by word in the accent colour (narration and dialogue; the others pop), slide up. Emphasis captions always pop |
| `keywords` | `colour`, `colour_scale` | key words of the narration in colour, or also 12 % bigger with a small bounce (90 → 105 → 100 %) |
| `title` | `static`, `slide`, `pop` | how the hook title comes in; its second line follows the first |
| `shake` | `false`, `true` | a tiny shake (0.3 s) on `surprise` sound effects |

- Where the cuts are: the reframe stage's shots, else the `cuts` the scene stage found (scene.json), else ffmpeg's
  scene score on the clip (only when a cut effect needs them). At most 12, at least 1 s apart, not in the first or last 0.4 s.
- Sound effects follow the picture: a `transition` the script placed within 0.3 s of a cut moves onto the cut, a `pop`
  or `surprise` within 0.3 s of a punch-in moves onto it. Nothing is added; `sound.sfx_max` and the 3 s spacing stay.
- Everything is computed from the job's files: a re-render is identical. `render.json` `effects` lists the cuts,
  freezes, punch-ins and shakes that were drawn.
- Cost: the picture moves by scaling the video area for a moment and cropping it back (`scale` with `eval=frame`,
  `crop`), flashes are `drawbox`, the whip blur is `avgblur`, freezes are `freezeframes`, the text is libass
  (`\t`, `\fscx`, `\move`, `\fad`, `\k`). All on the CPU, outside the effects nothing is scaled.
- A zoom or whip cut, punch-in, shake or freeze that would move or hold the picture while a translation of burned-in
  text is on it is left out (flash and the rest stay), in `plain` and `blur` alike: the translation and the blur are
  placed on the picture as it is. `render.json` `overlay.suppressed_effects` lists them.
- Proposed classes pick effects too (`lss.brain.propose`), from the same lists, but never a zoom: neither `cut: zoom` nor a punch-in. The built-in `cats` has none either. Both stay available for a class made by hand (editor, MCP).

### Where our text goes

- Our captions keep off the main subject. The locate step asks the vision model, on up to 6 frames, for the subject's
  box (`scene.json` `subjects`: `[{"t", "left", "top", "right", "bottom"}]`, 0-1 of the frame). A text is placed where
  it covers none of our other texts, then not the subject, then no burned-in text, closest to its usual place.
- Burned-in text that the viewer cannot read gets a translation drawn over it ([ocr.md](ocr.md#translation-over-burned-in-text)):
  the ocr stage finds each line with its exact box and time, our texts keep clear of it while it is shown, and the
  translation is centred on the centre of the line's box. Speech the burned-in text already says is not subtitled again.
- **Plain or blur** (`edit.subtitles.burned_in_mode`, request `captions.burned_in_mode`): `plain` leaves the picture
  alone, `blur` softens the source text under each translation, in exactly the frames the translation is shown. The
  job's own request wins, then the class as it was when the job chose it, then `blur`. A child class inherits the
  value of `cats`; `null` in a PATCH restores the inheritance. The text, its place and its colours are the same in both.
- **Three colour families, never mixed:** translations of burned-in text are white with a black stroke (a class cannot
  recolour them); speaker subtitles use one colour per detected voice (a detected voice never starts with white, grey
  or black: its first colour is the next swatch, sky blue `#69CEFF` first); our commentary (narration, reactions,
  emphasis, headline) is dark ink on a solid light box, plum `#30105C` (key words berry `#861244`) on gold `#FFDC4A`,
  or, when the gold is near a colour in use, deep teal on ice blue, forest on mint, indigo on apricot. A class's
  `primary`, `outline` and `accent` change speech only. `render.json` `colours` records what was used and why.
- A reaction caption shown for 0.3 s or more together with a narration caption and a dialogue line is left out:
  three layers of text at once are too much.

## Editing in the browser

The monitor's **Class editor** tab (`/monitor/editor`, [monitor.md](monitor.md#class-editor)) edits all of this on a
phone: fit, look with a live preview, effects (the preview plays them), sound effects and music, voice with a
preview, prompts; it also turns on
classes the pipeline proposed. It uses the routes below through the monitor.

## HTTP API (orchestrator, port 8095 on `lss-internal`)

| Call | Answer |
|---|---|
| `GET /classes` | `{"classes": [...]}` |
| `GET /classes/<id>` | the class plus `effective` and `samples` (job ids) |
| `GET /classes/<id>/sample.jpg?job=` | one 9:16 frame of a job of the class (see Proposed classes); 404 if none |
| `POST /classes` `{"id", "name", "fit", "status"?, "edit"?}` | 201 with the class and `rechecking` (held jobs that run again); 409 if the id exists |
| `PATCH /classes/<id>` with any of `name`, `status`, `fit`, `edit` | JSON merge patch: parts you leave out stay, `null` removes a value. A selection (`sound.sfx`, `music.bgm`) is merged per category: send `{"funny": null}` to drop one |
| `GET /held` | `{"held": [{"job_id", "url", "title", "uploader", "target_lang", "reason", "expected_class", "confidence", "candidates", "created_at", "held_since"}]}` |
| `POST /jobs/<id>/rerun` `{"class_id"?, "voiceover"?, "captions"?: {"burned_in_mode"}}` | 202; runs a finished job again from `classify` on. `class_id` forces a class, `null` lets the model decide again. `captions.burned_in_mode` (`plain`, `blur` or `null` = the class decides) is the only caption option a rerun can change; the other options of the request stay. 409 while it runs, after a cancel and after an approval |

## Adding a class

1. Look at `GET /classes` for a `proposed` class, or at `GET /held`: `expected_class` is a good start for `id`, `name` and `fit`.
2. Set the proposal to `draft` (or add the class with `POST /classes`). Held videos that fit are made right away.
3. Look at a finished video, adjust the class with `PATCH`, and make the video again with `rerun`.
4. Set `status` to `active`.

The decision is only as good as `fit`: describe the main subject, and use `exclude` for what is easily confused.

### Prompts that make a series

Give every class **one running premise** in `persona`, so that its videos feel like one show and not like re-posted clips (YouTube judges originality across the channel). Example for cats:

- `persona`: "A sports commentator who is sure the cats secretly run the house: every clip is one of their schemes, told like a match report."
- `script`: "Tell a small story (setup, twist, verdict). Give the cat a voice with inner_voice captions. End with a callback to the hook."

Proposed classes get such a premise from the model. Don't put a premise into the built-in `cats` itself: a class without its own prompts takes those of `cats`.

### Example classes

[`examples/classes/observation.json`](examples/classes/observation.json) (deadpan documentary: serif, full screen, no headline) and [`examples/classes/commentary.json`](examples/classes/commentary.json) (play-by-play commentator who predicts and then revises: two-line headline, accent `#FF2E63`). Both are drafts. To install one, copy it to `$LSS_CLASSES_DIR/<id>.json` or send its content with `POST /classes`.

## Where each text goes

- **Our commentary** (narration captions, headline) is in the top zone; **what speakers say** is in the bottom zone. A job's `captions.position` does not swap them.
- **Burned-in text that is not speech** (signs, labels, on-screen jokes) is translated on top of the original: one text per line of source text, centred on the centre of that line's box (the size is for reading, not the size of the box), white with a black stroke, no covering box. `blur` softens the source text underneath; `plain` does not. Texts that are on screen together never touch: where there is no room, the translation is left out and `render.json` says why.
- **Burned-in subtitles of the speech** (same words at the same time in the source language, small OCR errors allowed) get no second translation: the speech, completed with the words the printed subtitle left out (hesitations ignored), is translated once and drawn on the printed subtitle in its speaker's colour, with the original softened in `blur` (the default). If it cannot be drawn there it goes to the bottom and the original stays untouched. See [ocr.md](ocr.md#speech-on-its-printed-subtitle). `render.json` `matched_blocks` and `placements` list them.
- **Rows of one caption** (a title of two lines) are translated as one text and drawn once, centred on both rows; `blur` softens each row apart.
- A speaker subtitle stands on its bottom line at about 77 % of the frame height, above the Shorts title and buttons, in every layout, and always leaves at least one subtitle line (at its real font size) clear down to the bottom of the video area; more lines grow upwards, and a block too tall for the space under the centre zone gets a smaller font. A burned-in translation, and speech drawn on its printed subtitle, stays on its own box.
- A speaker subtitle whose place is full of source text moves further down (still leaving that line clear) rather than to the top. Only when it would sit on that text even there does it use the margin below.

## Who is talking

- **Voices from the sound.** The asr service gives every word a voice id (`S1`, `S2`, ...; `lss.asr.voices`, see [services/asr](../services/asr/README.md)). Sentences and cues never mix two voices.
- **One colour per detected voice.** The script stage (`lss.brain.speakers`) keeps every voice apart: a colour too many is better than a lost change of speaker. A colour says which voice, not how many people perform; one performer playing two roles may get several. A line without a voice is shown with the nearer voiced line before or after it (its `voice` stays empty).
- **One narrow merge.** A phrase of at least four words that starts under one voice id and is repeated at once (within 200 ms) and extended under another may be one turn; the first voice must be heard nowhere else and the second both before and after. Only when exactly one such pair exists is the text model asked, once (step `speaker_check`, no retry or repair), and only a clear `continuation` (confidence 0.95 or more) merges it. Otherwise no call is made. The scene and the viewer comments play no part.
- **Colours, no name labels.** The first group keeps the subtitle's own colour (white, yellow with the `emphasis` style, or the class's `primary`); the next ones get sky blue `#69CEFF`, peach `#FFAF86`, mint `#70E4A0`, lavender `#C6A0FF`, rose `#FF86BC` and further swatches, skipping one too close to a colour already used or to the class accent. One voice means the default colour only. The box or outline stays as in the style (black or white behind a fill that a class outline would make unreadable). A forced join of two groups' lines keeps each part's colour. Commentary and translations of the text in the picture keep their own styles.
- `script.json` has `voices` `{id, seconds, label: null, how}`, `people` `{id: P1.., voices, lines, colour, confidence, reason}`, `speaker_check` and each `dialogue` line its `dialogue_id`, `voice` and `person`. `speaker_check` is `rule` (no call: one voice, or no candidate), `model` (a clear answer), `uncertain` or `fallback` (no clear or no usable answer: every voice kept), `undetected` (no voice ids, one colour) or `none` (no speech). `render.json` `shown` records `person` and `colour`. The quality check warns on `uncertain`, `fallback` and `undetected`.

## One spoken comment

With `voiceover: once` the script writes exactly one commentary line, shown at the top: a hook at the start or a payoff at the end (`script.json` and `render.json` `voiceover_at`: `start` or `end`). There are no other narration lines and no extra captions. A payoff ends with the video, or holds the last frame up to 3 s. The joke and fact checks apply to that line, up to 3 rounds each; a line that still fails stays and the check is `failed`. `narration.voiceover: "none"` still turns the voice off.

## Captions in step with the picture

- **One schedule after TTS** (`lss.subs.schedule`). The render places all text together, with the recorded voice times, one layer at a time: our narration, then speech, then the script's own captions; a translation drawn over its original stays on that box. A translation drawn over its original stays as long as the original does. Speech or a translation that carries the video and finds no free time takes the time of a narration caption (never the opening line); our voice is still heard. `render.json` `schedule` lists what was left out or hidden, and `warnings` names it.
- **Readability.** At most 16 characters per line in Japanese, about 8 characters per second (12 at most), at least 0.8 s on screen, nothing after the end of the video, no empty translation.
- **Text that grows** (a list written line by line): the ocr stage records a state per line (`ocr.json` `states`), each translated on its own and shown from the moment it is fully visible.
- **False reads.** OCR text with fewer than 2 letters, shorter than 0.6 s, or "translated" into the same letters or into none of the output language is left alone in the picture.
- **Never in the middle of the picture.** Our captions, dialogue and free translations are placed only above 22 % or below 68 % of the video area's height (and above the Shorts buttons), then clear of the subject and of burned-in text. A translation drawn over its original stays where the original is; a text too tall for an edge gets smaller. `render.json` `centred_text` is the layout check: it lists any of our texts that reach into the middle, and each is a warning.
- **Nothing before its reveal.** The joke check reports lines that name something before the video shows it, and when it is shown; the line is rewritten, and if it is still early it starts later.
- **Checks.** `script.json` and `render.json` carry `checks` (`joke`, `fact`): `passed`, `fixed`, `failed`, `unverified` (the check could not run) or `not_needed`. `failed` and `unverified` are warnings, never a pass. What a check flags is rewritten and checked again, up to 3 rounds each, before it ends as `failed`; the joke rewrite changes only the flagged lines. A fact fix must keep the writer's own rules (no generic praise, nothing sold as proof, length limits); one that repeats the flagged text or breaks them is rewritten once more or the line is dropped. The fact check also flags a name for a thing that the comments or the on-screen text call something else. After TTS fitting, lines that changed are judged again (the fact check only reads texts it has not passed yet) (nothing is rewritten then; the result goes into `checks`).
- **What is said stays.** A spoken line is never left out for reading time: it is merged with the next or previous line of the same speaker, stays up until the next speech, or is replaced by a shorter translation the script stage asks for (`short`); if that is not enough, our narration caption gives way (the voice is still heard). `render.json` `schedule` lists `merged`, `shortened` and `narration_hidden`. A repeated line is left out only when its source text repeats too, and a changed last repeat (a pun or payoff) gets its own translation.

## Global rule: our voice opens every video

Whatever the class, the narration starts at 0 s with the hook (the first line has `kind: intro`). When the video starts with a pause, the intro fills it; when somebody talks right away, the intro lasts about 2.5 s and the original sound is ducked under it. The script prompt asks for it, and the code enforces it: an intro written for a later slot moves to 0 s, and a script without one is spoken from the hook title. Only `narration.voiceover: "none"` in a job request turns the voice off. The exception is `voiceover: once`, which may speak at the end only.
