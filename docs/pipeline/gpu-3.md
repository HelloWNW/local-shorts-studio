# Pipeline with 3 GPUs

Times are from [the scheduler model](README.md#assumptions): 3 videos queued at once, each a 10-minute landscape source cut to one ~45 s short. Grey bars = model loads, blue = TTS (voice-over).

### A. Text LLM on GPU 1, vision on GPU 2, ASR + reframe on GPU 3, TTS on CPU

Every model stays loaded. GPU 2 (vision) only works a few seconds per video.

```mermaid
gantt
  title 3 GPUs, TTS on CPU
  dateFormat X
  axisFormat %M:%S
  section GPU 1
  V1 highlight :120, 157
  V1 translate :157, 187
  V1 script :187, 200
  V2 highlight :210, 247
  V2 translate :247, 277
  V2 script :277, 290
  V3 highlight :330, 367
  V3 translate :367, 397
  V3 script :397, 410
  section GPU 2
  V1 describe :157, 164
  V2 describe :247, 254
  V3 describe :367, 374
  section GPU 3
  V1 ASR :30, 120
  V2 ASR :120, 210
  V1 reframe :210, 240
  V3 ASR :240, 330
  V2 reframe :330, 360
  V3 reframe :367, 397
  section Network (CPU)
  V1 fetch :0, 30
  V2 fetch :30, 60
  V3 fetch :60, 90
  V1 upload :305, 325
  V2 upload :410, 430
  V3 upload :515, 535
  section CPU
  V1 TTS :active, 200, 260
  V1 render :260, 305
  V2 TTS :active, 305, 365
  V2 render :365, 410
  V3 TTS :active, 410, 470
  V3 render :470, 515
```

| | |
|---|---|
| All 3 videos done | **8:55** |
| Video 1 uploaded | 5:25 |
| Video 2 uploaded | 7:10 |
| Video 3 uploaded | 8:55 |
| GPU 1 idle | 4:55 (55%); gaps ≥ 15 s: 0:00–2:00, 4:50–5:30, 6:50–8:55 |
| GPU 2 idle | 8:34 (96%); gaps ≥ 15 s: 0:00–2:37, 2:44–4:07, 4:14–6:07, 6:14–8:55 |
| GPU 3 idle | 2:55 (33%); gaps ≥ 15 s: 0:00–0:30, 6:37–8:55 |

### B. TTS on GPU 2, next to the vision model (recommended)

Vision (8.6 GB) + TTS (~2 GB) fit on one 11 GB card. GPU 2 was the idlest GPU, so TTS costs nothing there.

```mermaid
gantt
  title 3 GPUs, TTS on GPU 2
  dateFormat X
  axisFormat %M:%S
  section GPU 1
  V1 highlight :120, 157
  V1 translate :157, 187
  V1 script :187, 200
  V2 highlight :210, 247
  V2 translate :247, 277
  V2 script :277, 290
  V3 highlight :330, 367
  V3 translate :367, 397
  V3 script :397, 410
  section GPU 2
  V1 describe :157, 164
  V1 TTS :active, 200, 210
  V2 describe :247, 254
  V2 TTS :active, 290, 300
  V3 describe :367, 374
  V3 TTS :active, 410, 420
  section GPU 3
  V1 ASR :30, 120
  V2 ASR :120, 210
  V1 reframe :210, 240
  V3 ASR :240, 330
  V2 reframe :330, 360
  V3 reframe :367, 397
  section Network (CPU)
  V1 fetch :0, 30
  V2 fetch :30, 60
  V3 fetch :60, 90
  V1 upload :285, 305
  V2 upload :405, 425
  V3 upload :465, 485
  section CPU
  V1 render :240, 285
  V2 render :360, 405
  V3 render :420, 465
```

| | |
|---|---|
| All 3 videos done | **8:05** |
| Video 1 uploaded | 5:05 |
| Video 2 uploaded | 7:05 |
| Video 3 uploaded | 8:05 |
| GPU 1 idle | 4:05 (51%); gaps ≥ 15 s: 0:00–2:00, 4:50–5:30, 6:50–8:05 |
| GPU 2 idle | 7:14 (89%); gaps ≥ 15 s: 0:00–2:37, 2:44–3:20, 3:30–4:07, 4:14–4:50, 5:00–6:07, 6:14–6:50, 7:00–8:05 |
| GPU 3 idle | 2:05 (26%); gaps ≥ 15 s: 0:00–0:30, 6:37–8:05 |

### C. TTS on GPU 3, next to ASR and reframe

Also fits, but GPU 3 is busier (ASR for the next video), so TTS waits behind it.

```mermaid
gantt
  title 3 GPUs, TTS on GPU 3
  dateFormat X
  axisFormat %M:%S
  section GPU 1
  V1 highlight :120, 157
  V1 translate :157, 187
  V1 script :187, 200
  V2 highlight :210, 247
  V2 translate :247, 277
  V2 script :277, 290
  V3 highlight :370, 407
  V3 translate :407, 437
  V3 script :437, 450
  section GPU 2
  V1 describe :157, 164
  V2 describe :247, 254
  V3 describe :407, 414
  section GPU 3
  V1 ASR :30, 120
  V2 ASR :120, 210
  V1 reframe :210, 240
  V1 TTS :active, 240, 250
  V2 reframe :250, 280
  V3 ASR :280, 370
  V2 TTS :active, 370, 380
  V3 reframe :407, 437
  V3 TTS :active, 450, 460
  section Network (CPU)
  V1 fetch :0, 30
  V2 fetch :30, 60
  V3 fetch :60, 90
  V1 upload :295, 315
  V2 upload :425, 445
  V3 upload :505, 525
  section CPU
  V1 render :250, 295
  V2 render :380, 425
  V3 render :460, 505
```

| | |
|---|---|
| All 3 videos done | **8:45** |
| Video 1 uploaded | 5:15 |
| Video 2 uploaded | 7:25 |
| Video 3 uploaded | 8:45 |
| GPU 1 idle | 4:45 (54%); gaps ≥ 15 s: 0:00–2:00, 4:50–6:10, 7:30–8:45 |
| GPU 2 idle | 8:24 (96%); gaps ≥ 15 s: 0:00–2:37, 2:44–4:07, 4:14–6:47, 6:54–8:45 |
| GPU 3 idle | 2:15 (26%); gaps ≥ 15 s: 0:00–0:30, 6:20–6:47, 7:40–8:45 |

## Findings

- **GPU 2 (vision) is idle most of the time** (8:34 of 8:55 in variant A), the best place for TTS.
- **TTS on GPU 2:** all three videos done in 8:05, the first one in 5:05.
- TTS on GPU 3 also fits but waits behind the next video's ASR: 8:45.
- GPU 1 (text LLM) is again the critical path; DeepL translation or a faster text model shortens it most.
