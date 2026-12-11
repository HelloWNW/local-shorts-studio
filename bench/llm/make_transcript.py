"""Generate a synthetic ~15 min English cooking-stream transcript with one planted highlight.

The planted highlight (07:40-08:25) is the only genuinely surprising/funny moment, so a
good highlight model should select it. Output: testdata/transcript.json
"""
import json
import random
from pathlib import Path

random.seed(7)
FILLER = [
    "Okay so now we're going to chop the onions nice and thin.",
    "I like to keep the heat at medium for this part.",
    "A lot of people ask me what knife I use, it's just a cheap one honestly.",
    "Let me check the chat real quick, hi everyone who just joined.",
    "We'll let that simmer for a few minutes while I prep the garlic.",
    "Add a pinch of salt here, not too much, you can always add more later.",
    "This is my grandmother's recipe, she made it every Sunday.",
    "The trick is to not rush the browning step.",
    "Someone in chat asked about substitutes, you can use shallots instead.",
    "I'm going to stir this every thirty seconds or so.",
    "Smells really good already, I wish you could smell this.",
    "Now the carrots go in, diced about the same size as the onions.",
    "If your pan is too small things will steam instead of fry.",
    "I bought these tomatoes at the farmers market this morning.",
    "Let's taste it, hmm, needs a little more pepper.",
    "We're about halfway through, the sauce is starting to thicken.",
    "Quick reminder that the full recipe is in the description.",
    "I'll wash this cutting board real fast so we don't mix things up.",
]
HIGHLIGHT = [
    (460.0, "Okay now the fish goes in, this is the important part, gentle, gentle."),
    (466.5, "And I'm just going to grab the lemon from the fridge, one second."),
    (472.0, "Wait. Wait wait wait. Mochi! Mochi, no! Put that down!"),
    (477.5, "The cat just jumped on the counter and took the whole fish. The WHOLE fish."),
    (483.0, "She's under the table now, she's looking at me like I'm the problem."),
    (489.0, "Chat is going crazy, someone says the cat is the real chef. Honestly fair."),
    (495.0, "Okay. Plan B. We are making vegetable stew now. Mochi, you are banned from the kitchen."),
    (501.0, "I can't stop laughing, give me a second, oh my god."),
]


def fmt(t):
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


def main():
    segs, t = [], 0.0
    while t < 900.0:
        if 455.0 <= t < 505.0:
            t = 507.0
            continue
        dur = random.uniform(4.5, 7.5)
        segs.append({"start": round(t, 2), "end": round(t + dur, 2), "text": random.choice(FILLER)})
        t += dur + random.uniform(0.2, 1.0)
    for i, (start, text) in enumerate(HIGHLIGHT):
        end = HIGHLIGHT[i + 1][0] - 0.3 if i + 1 < len(HIGHLIGHT) else start + 5.0
        segs.append({"start": start, "end": round(end, 2), "text": text})
    segs.sort(key=lambda s: s["start"])
    out = {
        "metadata": {
            "title": "Sunday cooking stream: grandma's fish stew",
            "uploader": "synthetic-test-channel",
            "description": "Cooking my grandmother's fish stew live. Recipe below.",
            "top_comments": ["the cat is the real chef lmao", "8:00 is gold", "RIP the fish"],
        },
        "planted_highlight": {"start": 460.0, "end": 506.0},
        "segments": segs,
        "text_with_timestamps": "\n".join(f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in segs),
    }
    out_dir = Path(__file__).with_name("testdata")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "transcript.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(len(segs), "segments,", len(out["text_with_timestamps"].split()), "words")


if __name__ == "__main__":
    main()
