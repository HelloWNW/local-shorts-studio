# Sounds: effects and background music

Two libraries, one system: **sfx** (short sound effects) and **bgm** (background music). Clips are grouped in **categories** by meaning, such as `surprise` or `calm`. A class chooses which categories and clips it uses ([classes.md](classes.md)). The language model picks a *category* for each moment. It never sees clip names. The render then picks a clip in that category at random.

## Categories

| Field | Meaning |
|---|---|
| `id` | `a-z`, `0-9`, `-`; 2 to 32 characters; `categories` and `clips` are reserved |
| `kind` | `sfx` or `bgm` |
| `name` | up to 60 characters, shown in the editor |
| `description` | up to 300 characters. The language model reads it to choose the category, so describe the *moment* (sfx) or the *mood* (bgm), not the sound |
| `builtin` | built-in categories ship with the images; they can't be changed or deleted, only left unselected |
| `clips` | `[{id, name, duration_sec, sha256, builtin, added_at}]` |

Built in:

| kind | category | clips | used for |
|---|---|---|---|
| sfx | `surprise` | record-scratch | a sudden shock, the twist |
| sfx | `funny` | boing, laugh-short | a fall, a fail, the punchline |
| sfx | `focus` | ding | a clever move, a detail noticed |
| sfx | `pop` | pop | something appears |
| sfx | `transition` | whoosh | fast movement, a change |
| bgm | `upbeat` | upbeat (16 s loop) | playful, funny, cheerful |
| bgm | `calm` | calm (19 s loop) | cute, cosy, heart-warming |
| bgm | `suspense` | suspense (20 s loop) | a build-up to a surprise |

The built-in clips are synthesised by `sounds/make_sounds.py`, so they are CC0. A built-in file is used only if `sounds/LICENSES.csv` lists it.

## Files

- Built-in: `sounds/<kind>/<category>/<clip>.wav` in the repo, `/app/sounds` in the orchestrator and render images (`LSS_BUILTIN_SOUNDS_DIR`).
- User clips: `$LSS_SOUNDS_DIR/<kind>/<category>/<clip>.wav` (default `/data/sounds`), plus `library.json` with the user's categories and clips. Only the orchestrator writes there, under a file lock with atomic replaces. The render reads the same folder through its `/data` mount.

## Uploads

`POST /sounds/<kind>/<category>/clips?name=<name>`. The body is the file itself, `Content-Type: application/octet-stream`.

| kind | max size | max length | level after conversion |
|---|---|---|---|
| sfx | 2 MB | 6 s | peak at -1 dBFS |
| bgm | 25 MB | 240 s | about -20 LUFS |

- Only wav, mp3, ogg (Vorbis or Opus), flac and m4a are accepted. The format is recognised from the file's first bytes. ffprobe and ffmpeg are then told that format (`-f`) and allowed only the `file` protocol, so ffmpeg never guesses a format and never opens playlists, concat lists or URLs.
- The file must contain audio and no video (cover art is allowed). Silent files are refused.
- The result is a 48 kHz stereo 16-bit wav. The upload itself is deleted at once and never kept.
- The body is streamed to disk, never held in memory. A larger body gets 413 before it is read, and a refused file gets 415 with the reason.
- The clip id comes from the name (`Squeak toy` becomes `squeak-toy`; a name without Latin letters becomes `clip`, `clip-2`, ...).
- At most 40 categories per kind, 30 clips per category, and 2 GB for all user clips together (507 when full).

## Delete rules

- Built-in categories and clips can't be deleted (409 `sound_builtin`).
- A category that a class names in `sound.sfx` or `music.bgm`, or a clip that a class names in its list, can't be deleted. The answer is 409 `sound_in_use` with `classes` listing who uses it. `"all"` does not name a clip, so such a clip can be deleted.
- Deleting a category deletes its clips.

## How a video gets its sounds

1. When the classify stage picks the class, the job's class copy (`classify/class_snapshot.json`) records `sounds`: for each category the class enables, its clips with id, sha256 and file. A later change to the library doesn't change that job.
2. The script stage lists the enabled sfx categories, with their descriptions, to the text model. The model returns `{"time_sec", "category"}` for each effect. If the class has two or more bgm categories, the model also picks one `music` mood for the whole video; with one, that one is used.
3. The render chooses one clip per effect at random, seeded with the job id and the effect's index, so rendering again gives the same sound. A clip whose file is gone or changed (sha256) is left out.
4. Music: one clip, looped or cut to the video length, faded in and out (`fade_sec`), brought to -20 LUFS, then set to `volume` (default 0.25), and ducked by `duck_db` (default -10 dB) while our voice speaks. `render.json` reports `sfx` (category, clip, time) and `music` (category, clip, volume).

Scripts written before categories carry `{"tag": "pop"}`. The render maps old tags to categories (`whoosh` to `transition`, `ding` to `focus`, `boing` and `laugh-short` to `funny`, `record-scratch` to `surprise`).

## HTTP API (orchestrator, port 8095 on `lss-internal`)

| Call | Answer |
|---|---|
| `GET /sounds?kind=sfx\|bgm` | `{"sfx": [category...], "bgm": [...]}`, only the asked kind with `kind=` |
| `POST /sounds/<kind>/categories` `{id, name, description}` | 201 the category; 409 if the id exists |
| `PATCH /sounds/<kind>/categories/<id>` `{name?, description?}` | the category; 409 for a built-in one |
| `DELETE /sounds/<kind>/categories/<id>` | `{"deleted", "kind"}`; 409 if built in or in use |
| `POST /sounds/<kind>/<category>/clips?name=` | 201 the clip plus `category`; 413, 415 as above |
| `DELETE /sounds/<kind>/<category>/clips/<clip_id>` | `{"deleted", "kind", "category"}` |
| `GET /sounds/<kind>/<category>/clips/<clip_id>.wav` | `audio/wav`, with Range and HEAD (the editor's play button) |
| `GET /render/options` | `{"fonts", "voice_references", "effects", "limits"}`: what the class editor may offer, with the ranges of every number; `effects` lists the choices of each effect field and `default` |
