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
    "subtitles": {"accent": "#38C6F4", "size_scale": 1.1},
    "sound": {"sfx": {"funny": "all", "pop": ["pop"]}, "sfx_max": 3, "duck_db": -10},
    "music": {"bgm": {"upbeat": "all", "calm": "all"}, "volume": 0.2, "duck_db": -12, "fade_sec": 1.5},
    "frame": {"background": "#1B1F3A", "corner_radius_pct": 6},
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
| `edit.voice.<ja\|en>` | a voice as in `tts.voices` of `config.yaml`: `voice_caption`, `style_caption`, `tag`, `reference` (`cute`, `bubbly`), `seed`, `speed`. The script length follows `speed` |
| `edit.subtitles` | `font` (`Noto Sans CJK JP` or `Noto Serif CJK JP`; English uses the matching Latin font), `primary` (dialogue, narration, second title line), `outline` (outline, or the box behind a text), `accent` (first title line, reactions, key words), `size_scale` 0.6 to 1.4 (not the title) |
| `edit.sound` | `sfx`: sound-effect categories and clips, `{"<category>": ["<clip>", ...] \| "all"}` ([sounds.md](sounds.md)); a category left out is not used, `"all"` also takes clips added later. `sfx_max` 0 to 5, `sfx_volume` 0 to 2, `duck_db` -40 to 0 (the original sound under our voice) |
| `edit.music` | `bgm`: background-music categories, the same form; `{}` = no music (the default of `cats`). `volume` 0 to 1 (default 0.25), `duck_db` -40 to 0 under our voice (default -10), `fade_sec` 0 to 3 (default 1) |
| `edit.frame` | `background` `#RRGGBB`: colour of the bands above and below the video (default `#000000`); `corner_radius_pct` 0 to 50: rounded corners of the video area, in % of its shorter side (default 0) |
| `edit.prompts` | plain text, up to 2000 characters each: `persona` (who comments), `highlight` (what makes a good moment), `script` (how to write), `metadata` (title, description, hashtags) |

- Every `edit` field is optional. A missing one has the value of `cats`, including changes made to `cats`. A voice counts as one field.
- Exception: a class without `sound.sfx` gets every sfx category, also ones added later, not the choice of `cats`.
- `sound.sfx_tags` (the old list of effect names) is still read and turned into categories: `whoosh` = `transition`, `ding` = `focus`, `boing` and `laugh-short` = `funny`, `record-scratch` = `surprise`, `pop` = `pop`.
- Categories and clips a class names must be in the library (400 `class_invalid` otherwise).
- An empty prompt (`""`) means "nothing", also when `cats` has a text there.
- Prompts are added to the end of the system prompts. They set tone and taste; they do not replace our rules or the JSON format.
- Unknown keys are refused. A file that cannot be read is skipped with a log line.
- The voices of the built-in `cats` come from `config.yaml`. Changing `cats` writes a file that keeps the voices of that moment.
- There can be at most 20 classes.

## Editing in the browser

The monitor's **Class editor** tab (`/monitor/editor`, [monitor.md](monitor.md#class-editor)) edits all of this on a
phone: fit, look with a live preview, sound effects and music, voice with a preview, prompts; it also turns on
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
| `POST /jobs/<id>/rerun` `{"class_id"?}` | 202; runs a finished job again from `classify` on. `class_id` forces a class, `null` lets the model decide again. 409 while it runs, after a cancel and after an approval |

## Adding a class

1. Look at `GET /classes` for a `proposed` class, or at `GET /held`: `expected_class` is a good start for `id`, `name` and `fit`.
2. Set the proposal to `draft` (or add the class with `POST /classes`). Held videos that fit are made right away.
3. Look at a finished video, adjust the class with `PATCH`, and make the video again with `rerun`.
4. Set `status` to `active`.

The decision is only as good as `fit`: describe the main subject, and use `exclude` for what is easily confused.

## Global rule: our voice opens every video

Whatever the class, the narration starts at 0 s with the hook (the first line has `kind: intro`). When the video starts with a pause, the intro fills it; when somebody talks right away, the intro lasts about 2.5 s and the original sound is ducked under it. The script prompt asks for it, and the code enforces it: an intro written for a later slot moves to 0 s, and a script without one is spoken from the hook title. Only `narration.voiceover: "none"` in a job request turns the voice off.
