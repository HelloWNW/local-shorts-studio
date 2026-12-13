# Pipeline with 2 GPUs

Times are from [the scheduler model](README.md#assumptions): 3 videos queued at once, each a 10-minute landscape source cut to one ~45 s short. Grey bars = model loads, blue = TTS (voice-over).

### A. Text LLM on GPU 1; ASR + vision + reframe on GPU 2; TTS on CPU

Both GPUs keep their models loaded. The CPU becomes the bottleneck: it renders and voices every video.

```mermaid
gantt
  title 2 GPUs, TTS on CPU
  dateFormat X
  axisFormat %M:%S
  section GPU 1
  V1 highlight :120, 157
  V1 translate :157, 187
  V2 highlight :210, 247
  V1 script :247, 260
  V2 translate :260, 290
  V2 script :290, 303
  V3 highlight :374, 411
  V3 translate :411, 441
  V3 script :448, 461
  section GPU 2
  V1 ASR :30, 120
  V2 ASR :120, 210
  V1 reframe :210, 240
  V1 describe :240, 247
  V2 reframe :247, 277
  V2 describe :277, 284
  V3 ASR :284, 374
  V3 reframe :411, 441
  V3 describe :441, 448
  section Network (CPU)
  V1 fetch :0, 30
  V2 fetch :30, 60
  V3 fetch :60, 90
  V1 upload :365, 385
  V2 upload :470, 490
  V3 upload :575, 595
  section CPU
  V1 TTS :active, 260, 320
  V1 render :320, 365
  V2 TTS :active, 365, 425
  V2 render :425, 470
  V3 TTS :active, 470, 530
  V3 render :530, 575
```

| | |
|---|---|
| All 3 videos done | **9:55** |
| Video 1 uploaded | 6:25 |
| Video 2 uploaded | 8:10 |
| Video 3 uploaded | 9:55 |
| GPU 1 idle | 5:55 (60%); gaps ≥ 15 s: 0:00–2:00, 3:07–3:30, 5:03–6:14, 7:41–9:55 |
| GPU 2 idle | 3:34 (36%); gaps ≥ 15 s: 0:00–0:30, 6:14–6:51, 7:28–9:55 |

### B. Same, TTS on GPU 2 (does not fit)

GPU 2 has no room for TTS next to ASR (1.6 GB) + 8B vision model (8.6 GB) + reframe, so models keep evicting each other and reloading. Worse than the CPU.

```mermaid
gantt
  title 2 GPUs, TTS on GPU 2
  dateFormat X
  axisFormat %M:%S
  section GPU 1
  V1 highlight :120, 157
  V1 translate :157, 187
  V2 highlight :210, 247
  V1 script :247, 260
  V2 translate :260, 290
  V2 script :440, 453
  V3 highlight :560, 597
  V3 translate :597, 627
  V3 script :765, 778
  section GPU 2
  V1 ASR :30, 120
  V2 ASR :120, 210
  V1 reframe :210, 240
  V1 describe :240, 247
  V2 reframe :247, 277
  load tts :done, 277, 297
  V1 TTS :active, 297, 307
  load vision :done, 307, 433
  V2 describe :433, 440
  load asr :done, 440, 470
  V3 ASR :470, 560
  load tts :done, 560, 580
  V2 TTS :active, 580, 590
  load reframe :done, 597, 602
  V3 reframe :602, 632
  load vision :done, 632, 758
  V3 describe :758, 765
  load tts :done, 778, 798
  V3 TTS :active, 798, 808
  section Network (CPU)
  V1 fetch :0, 30
  V2 fetch :30, 60
  V3 fetch :60, 90
  V1 upload :352, 372
  V2 upload :635, 655
  V3 upload :853, 873
  section CPU
  V1 render :307, 352
  V2 render :590, 635
  V3 render :808, 853
```

| | |
|---|---|
| All 3 videos done | **14:33** |
| Video 1 uploaded | 6:12 |
| Video 2 uploaded | 10:55 |
| Video 3 uploaded | 14:33 |
| GPU 1 idle | 10:33 (73%); gaps ≥ 15 s: 0:00–2:00, 3:07–3:30, 4:50–7:20, 7:33–9:20, 10:27–12:45, 12:58–14:33 |
| GPU 2 idle | 1:55 (13%); gaps ≥ 15 s: 0:00–0:30, 13:28–14:33 |

### C. 4B vision model, TTS on GPU 2 (recommended)

A 4B vision model (~3.3 GB) leaves room for TTS, so ASR, vision, reframe and TTS all stay loaded on GPU 2.

```mermaid
gantt
  title 2 GPUs, 4B vision, TTS on GPU 2
  dateFormat X
  axisFormat %M:%S
  section GPU 1
  V1 highlight :120, 157
  V1 translate :157, 187
  V2 highlight :210, 247
  V1 script :247, 260
  V2 translate :260, 290
  V3 highlight :336, 373
  V3 translate :373, 403
  V2 script :403, 416
  V3 script :418, 431
  section GPU 2
  V1 ASR :30, 120
  V2 ASR :120, 210
  V1 reframe :210, 240
  V1 describe :240, 246
  V3 ASR :246, 336
  V1 TTS :active, 336, 346
  V2 reframe :346, 376
  V2 describe :376, 382
  V3 reframe :382, 412
  V3 describe :412, 418
  V2 TTS :active, 418, 428
  V3 TTS :active, 431, 441
  section Network (CPU)
  V1 fetch :0, 30
  V2 fetch :30, 60
  V3 fetch :60, 90
  V1 upload :391, 411
  V2 upload :473, 493
  V3 upload :518, 538
  section CPU
  V1 render :346, 391
  V2 render :428, 473
  V3 render :473, 518
```

| | |
|---|---|
| All 3 videos done | **8:58** |
| Video 1 uploaded | 6:51 |
| Video 2 uploaded | 8:13 |
| Video 3 uploaded | 8:58 |
| GPU 1 idle | 4:58 (55%); gaps ≥ 15 s: 0:00–2:00, 3:07–3:30, 4:50–5:36, 7:11–8:58 |
| GPU 2 idle | 2:10 (24%); gaps ≥ 15 s: 0:00–0:30, 7:21–8:58 |

## Findings

- **VRAM on GPU 2 decides where TTS can go.** With the 8B vision model there is no room, and forcing TTS onto GPU 2 makes it slower (14:33) than the CPU (9:55).
- **With a 4B vision model, TTS fits on GPU 2** and the queue finishes in 8:58.
- **GPU 1 (text LLM) is the critical path** in all three variants: highlight, translate and script run there. Using DeepL for translation takes ~30 s per video off it.
