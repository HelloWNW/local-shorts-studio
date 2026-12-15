# Classes

A class says **which videos belong together** and **how such a video is edited**: voice, subtitle look, sound effects and extra prompts. `cats` is built in and holds the defaults. Creating classes is a draft feature: a new class has the status `draft` until you set it to `active`.

## From video to class

The `classify` stage runs after the transcription and before anything is cut.

1. It takes 4 to 8 frames spread over the source video, the first 1500 characters of the transcript, the title, description and uploader, and the 5 most liked comments.
2. One call to the vision model says what the video shows, which class it would need if any class could be created, how well each existing class fits, and what it decides. "None" is a normal answer. A choice with a confidence under 0.5 counts as "none" too.
3. The result is in `<job>/classify/classify.json`: `class_id`, `confidence`, `reason`, `candidates`, `classes_version`, and `expected_class` (`id`, `name`, `description`, `reason_code`) when nothing fits.
4. The class that was used is copied to `<job>/classify/class_snapshot.json`, with `effective`, its edit setup after all fallbacks. Later stages only read this copy, so changing a class never affects a job halfway.

`class_id` in the job request (or `lss run --class <id>`) forces a class and skips the model.

### No class fits

The job ends with the status `out_of_class`. That is not a failure: the job folder stays with the source video, and `GET /held` lists it with the reason and the expected class.

Held jobs are checked again by themselves when a class is added or changed. Each job remembers the class versions it was compared with, so it is checked once per change, also if the change came while the service was down. A job that now fits goes on to a finished video without a new download or transcription. To discard a held job, cancel it.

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
    "sound": {"sfx_tags": ["pop", "boing"], "sfx_max": 3, "duck_db": -10},
    "prompts": {"persona": "A proud dog dad who never admits that his dog did anything wrong."}
  }
}
```

| Field | Meaning |
|---|---|
| `id` | `a-z`, `0-9`, `-`; 2 to 32 characters; cannot change |
| `status` | `active` and `draft` classes take part in classification, `disabled` ones do not |
| `version` | goes up with every change; set by the service |
| `fit` | what the vision model reads. `description` up to 500 characters, `include` and `exclude` up to 10 items of 120 |
| `edit.voice.<ja\|en>` | a voice as in `tts.voices` of `config.yaml`: `voice_caption`, `style_caption`, `tag`, `reference` (`cute`, `bubbly`), `seed`, `speed`. The script length follows `speed` |
| `edit.subtitles` | `font` (`Noto Sans CJK JP` or `Noto Serif CJK JP`; English uses the matching Latin font), `primary` (dialogue, narration, second title line), `outline` (outline, or the box behind a text), `accent` (first title line, reactions, key words), `size_scale` 0.6 to 1.4 (not the title) |
| `edit.sound` | `sfx_tags` (folders in `sfx/`), `sfx_max` 0 to 5, `sfx_volume` 0 to 2, `duck_db` -40 to 0 (the original sound under our voice) |
| `edit.prompts` | plain text, up to 2000 characters each: `persona` (who comments), `highlight` (what makes a good moment), `script` (how to write), `metadata` (title, description, hashtags) |

- Every `edit` field is optional. A missing one has the value of `cats`, including changes made to `cats`. A voice counts as one field.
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
| `GET /classes/<id>` | the class plus `effective` |
| `POST /classes` `{"id", "name", "fit", "status"?, "edit"?}` | 201 with the class and `rechecking` (held jobs that run again); 409 if the id exists |
| `PATCH /classes/<id>` with any of `name`, `status`, `fit`, `edit` | JSON merge patch: parts you leave out stay, `null` removes a value |
| `GET /held` | `{"held": [{"job_id", "url", "title", "uploader", "target_lang", "reason", "expected_class", "confidence", "candidates", "created_at", "held_since"}]}` |
| `POST /jobs/<id>/rerun` `{"class_id"?}` | 202; runs a finished job again from `classify` on. `class_id` forces a class, `null` lets the model decide again. 409 while it runs, after a cancel and after an approval |

## Adding a class

1. Look at `GET /held`: `expected_class` is a good start for `id`, `name` and `fit`.
2. Add it with `POST /classes`. Held videos that fit are made right away.
3. Look at a finished video, adjust the class with `PATCH`, and make the video again with `rerun`.
4. Set `status` to `active`.

The decision is only as good as `fit`: describe the main subject, and use `exclude` for what is easily confused.
