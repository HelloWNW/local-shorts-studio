# Pipeline with 1 GPU

Times are from [the scheduler model](README.md#assumptions): 3 videos queued at once, each a 10-minute landscape source cut to one ~45 s short. Grey bars = model loads, blue = TTS (voice-over).

### A. One video at a time (naive)

Every video swaps ASR → text LLM on the only GPU, so each video pays a ~4-minute model load.

```mermaid
gantt
  title 1 GPU, per video, TTS on CPU
  dateFormat X
  axisFormat %M:%S
  section GPU 1
  V1 ASR :30, 120
  load textvision :done, 120, 360
  V1 highlight :360, 397
  V1 translate :397, 427
  V1 describe :427, 434
  V1 script :434, 447
  load asr :done, 447, 477
  V2 ASR :477, 567
  load textvision :done, 567, 807
  V2 highlight :807, 844
  V2 translate :844, 874
  V2 describe :874, 881
  V2 script :881, 894
  load asr :done, 894, 924
  V3 ASR :924, 1014
  load textvision :done, 1014, 1254
  V3 highlight :1254, 1291
  V3 translate :1291, 1321
  V3 describe :1321, 1328
  V3 script :1328, 1341
  section Network (CPU)
  V1 fetch :0, 30
  V2 fetch :30, 60
  V3 fetch :60, 90
  V1 upload :592, 612
  V2 upload :1039, 1059
  V3 upload :1486, 1506
  section CPU
  V1 reframe :397, 487
  V1 TTS :active, 487, 547
  V1 render :547, 592
  V2 reframe :844, 934
  V2 TTS :active, 934, 994
  V2 render :994, 1039
  V3 reframe :1291, 1381
  V3 TTS :active, 1381, 1441
  V3 render :1441, 1486
```

| | |
|---|---|
| All 3 videos done | **25:06** |
| Video 1 uploaded | 10:12 |
| Video 2 uploaded | 17:39 |
| Video 3 uploaded | 25:06 |
| GPU 1 idle | 3:15 (13%); gaps ≥ 15 s: 0:00–0:30, 22:21–25:06 |

### B. Batched by stage, TTS on CPU

Run ASR for all queued videos, then load the text LLM once and do every text step for all of them. The text model is multimodal (vision on), so describing frames needs no swap. TTS runs on the CPU.

```mermaid
gantt
  title 1 GPU, batched by stage, TTS on CPU
  dateFormat X
  axisFormat %M:%S
  section GPU 1
  V1 ASR :30, 120
  V2 ASR :120, 210
  V3 ASR :210, 300
  load textvision :done, 300, 540
  V1 highlight :540, 577
  V2 highlight :577, 614
  V3 highlight :614, 651
  V1 translate :651, 681
  V2 translate :681, 711
  V3 translate :711, 741
  V1 describe :741, 748
  V2 describe :748, 755
  V3 describe :755, 762
  V1 script :762, 775
  V2 script :775, 788
  V3 script :788, 801
  section Network (CPU)
  V1 fetch :0, 30
  V2 fetch :30, 60
  V3 fetch :60, 90
  V1 upload :1072, 1092
  V2 upload :1117, 1137
  V3 upload :1162, 1182
  section CPU
  V1 reframe :577, 667
  V2 reframe :667, 757
  V3 reframe :757, 847
  V1 TTS :active, 847, 907
  V2 TTS :active, 907, 967
  V3 TTS :active, 967, 1027
  V1 render :1027, 1072
  V2 render :1072, 1117
  V3 render :1117, 1162
```

| | |
|---|---|
| All 3 videos done | **19:42** |
| Video 1 uploaded | 18:12 |
| Video 2 uploaded | 18:57 |
| Video 3 uploaded | 19:42 |
| GPU 1 idle | 6:51 (35%); gaps ≥ 15 s: 0:00–0:30, 13:21–19:42 |

### C. Batched by stage, TTS on GPU (recommended)

Same as B, but after the last LLM step the GPU swaps to the TTS model once (~20 s) and voices all three scripts.

```mermaid
gantt
  title 1 GPU, batched by stage, TTS on GPU 1
  dateFormat X
  axisFormat %M:%S
  section GPU 1
  V1 ASR :30, 120
  V2 ASR :120, 210
  V3 ASR :210, 300
  load textvision :done, 300, 540
  V1 highlight :540, 577
  V2 highlight :577, 614
  V3 highlight :614, 651
  V1 translate :651, 681
  V2 translate :681, 711
  V3 translate :711, 741
  V1 describe :741, 748
  V2 describe :748, 755
  V3 describe :755, 762
  V1 script :762, 775
  V2 script :775, 788
  V3 script :788, 801
  load tts :done, 801, 821
  V1 TTS :active, 821, 831
  V2 TTS :active, 831, 841
  V3 TTS :active, 841, 851
  section Network (CPU)
  V1 fetch :0, 30
  V2 fetch :30, 60
  V3 fetch :60, 90
  V1 upload :892, 912
  V2 upload :937, 957
  V3 upload :982, 1002
  section CPU
  V1 reframe :577, 667
  V2 reframe :667, 757
  V3 reframe :757, 847
  V1 render :847, 892
  V2 render :892, 937
  V3 render :937, 982
```

| | |
|---|---|
| All 3 videos done | **16:42** |
| Video 1 uploaded | 15:12 |
| Video 2 uploaded | 15:57 |
| Video 3 uploaded | 16:42 |
| GPU 1 idle | 3:01 (18%); gaps ≥ 15 s: 0:00–0:30, 14:11–16:42 |

## Findings

- **Batch by stage, not by video.** Swapping the big text model costs ~4 minutes, so doing it once per queue instead of once per video cuts the total from 25:06 to 19:42.
- **Put TTS on the GPU after the LLM batch.** One extra swap (~20 s) is cheaper than three CPU voice-overs: total 16:42.
- **Idle GPU time** is small (only while waiting for downloads at the start); the swaps are the cost to reduce.
- Trade-off: with batching, the first video finishes later (15:12 instead of 10:12); for a queue, all three finish much sooner.
