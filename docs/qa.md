# Automatic quality check

The last stage of every job, `qa`, runs after `render` in the orchestrator (CPU, ffmpeg). It writes `out/qa.json`.

## What it checks

| Check | Looks at | Fault of | Stage that runs again |
|---|---|---|---|
| `story` | the script's story check failed or could not run (includes lines about something not yet on screen) | model | `script` |
| `facts` | the fact check failed or could not run, or a fix became generic praise | model | `script` |
| `translation` | a line or a sentence in the picture without a translation | model | `subs` |
| `line_length` | a line over the character limit, or a narration line that did not fit the video | model | `subs` (dialogue, text in the picture) or `script` |
| `reading_speed` | a translation too long to read in its time | model | `subs` |
| `left_out` | dialogue with no time on screen | model | `subs` |
| `video`, `decode`, `format`, `sync`, `loudness` | the file: full decode, streams, size, frame rate, A/V offsets, loudness | pipeline | none |
| `text_outside`, `voice_outside`, `caption_sync`, `centred_text` | where and when texts are shown | pipeline | none |

Text that is too short to cut, speech shown as it was said, and dropped captions of our own are warnings. Without a
local text model (nothing translated, or DeepL), translation faults are not sent back.
Doubt about who speaks (`speakers`: the check was unsure or failed, so the voices keep separate subtitle colours, or no
voices were detected; see [classes.md](classes.md#who-is-talking)) is a warning too.

## What happens

- **Result** `passed` or `warnings`: the job succeeds. Warnings never cause a retry.
- **Model fault:** the job goes back to the stage that wrote the text, with the findings added to its prompt
  (`qa/feedback.json`), and every stage after it runs again. Retries are counted per check: at most 5 for each.
  When `subs` and `script` are both at fault, `subs` runs first and `script` after it, both with their findings.
- **A check still failing after 5 retries, or any pipeline fault:** the job ends `failed` with error code `qa_failed`
  and the reasons in its message. Pipeline faults are marked "pipeline bug". Its files and last video are kept.
- Running the job again (`POST /jobs/<id>/rerun`) starts the counting anew.

## Where it shows

`qa` (`result`, `attempts`, `retrying`, `reasons`) is part of `GET /jobs/<id>`, `result.json`, the review list
(`GET /reviews`), the MCP tools `get_status`, `get_result` and `list_reviews`, and the monitor's job view.
`get_status` of a `qa_failed` job also has a link to its video.
