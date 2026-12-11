"""Task-level benchmark against a llama.cpp server (OpenAI-compatible API). Stdlib only.

Tasks (each repeated --repeat times; first run counts as warm-up and is reported separately):
  highlight  : pick clips from a 15-min transcript -> JSON (schema-constrained); checks planted highlight
  narration  : write a Japanese narration script + title from JA subtitles + scene notes -> JSON
  vision     : describe 4 frames -> JSON; checks the title card text "SINTEL" is read

Writes one JSON line per run to --out and prints a summary.
"""
import argparse
import base64
import json
import statistics
import time
import urllib.request
from pathlib import Path

HIGHLIGHT_SCHEMA = {
    "type": "object",
    "properties": {
        "segments": {
            "type": "array", "minItems": 1, "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "number"}, "end": {"type": "number"},
                    "score": {"type": "number"}, "reason": {"type": "string"}, "hook": {"type": "string"},
                },
                "required": ["start", "end", "score", "reason", "hook"],
            },
        }
    },
    "required": ["segments"],
}
NARRATION_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "narration": {"type": "string"}},
    "required": ["title", "narration"],
}
VISION_SCHEMA = {
    "type": "object",
    "properties": {
        "setting": {"type": "string"}, "people": {"type": "string"}, "action": {"type": "string"},
        "notable_objects": {"type": "array", "items": {"type": "string"}},
        "visible_text": {"type": "array", "items": {"type": "string"}}, "mood": {"type": "string"},
    },
    "required": ["setting", "people", "action", "notable_objects", "visible_text", "mood"],
}

JA_SUBS = """[00:00] さて、魚を入れます。ここが大事なところ。そっと、そっとね。
[00:06] レモンを冷蔵庫から取ってきます。ちょっと待ってて。
[00:12] 待って。待って待って。モチ！モチ、だめ！置きなさい！
[00:17] 猫がカウンターに飛び乗って魚を丸ごと持っていった。丸ごとだよ。
[00:23] 今テーブルの下にいる。私が悪いみたいな顔でこっちを見てる。
[00:29] チャットが大騒ぎ。猫が本当のシェフだって。正直その通り。
[00:35] よし、プランB。野菜シチューにします。モチ、キッチン出入り禁止。
[00:41] 笑いが止まらない、ちょっと待って、もう無理。"""
SCENE_NOTES = "Home kitchen, one host at the stove, a grey cat leaps onto the counter and runs off with a raw fish; host laughs."


def post(url, payload, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_healthy(base, limit=1800):
    t0 = time.time()
    while time.time() - t0 < limit:
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(2)
    raise SystemExit("server never became healthy")


def chat(base, messages, schema, max_tokens):
    payload = {
        "messages": messages, "temperature": 0.3, "max_tokens": max_tokens,
        "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.time()
    r = post(base + "/v1/chat/completions", payload)
    wall = time.time() - t0
    content = r["choices"][0]["message"].get("content") or ""
    try:
        parsed, valid = json.loads(content), True
    except json.JSONDecodeError:
        parsed, valid = None, False
    tm = r.get("timings", {})
    return {
        "wall_s": round(wall, 2), "valid_json": valid, "parsed": parsed, "raw": content[:2000],
        "prompt_tokens": r.get("usage", {}).get("prompt_tokens"), "completion_tokens": r.get("usage", {}).get("completion_tokens"),
        "pp_tps": round(tm.get("prompt_per_second", 0), 1), "tg_tps": round(tm.get("predicted_per_second", 0), 1),
    }


def task_highlight(base, data):
    tr = data["transcript"]
    sys_p = ("You select the most engaging moments of a video for vertical short clips. "
             "Times are in seconds. Each clip must be 20-60 seconds and start/end on line boundaries.")
    user = (f"Title: {tr['metadata']['title']}\nDescription: {tr['metadata']['description']}\n"
            f"Top comments: {tr['metadata']['top_comments']}\nFocus: funniest moment\n\n"
            f"Transcript ([start-end] in seconds):\n{tr['text_with_timestamps']}\n\nReturn up to 3 segments, best first.")
    res = chat(base, [{"role": "system", "content": sys_p}, {"role": "user", "content": user}], HIGHLIGHT_SCHEMA, 800)
    ph = tr["planted_highlight"]
    hit = False
    if res["valid_json"]:
        for s in res["parsed"].get("segments", [])[:1]:
            ov = max(0.0, min(s["end"], ph["end"]) - max(s["start"], ph["start"]))
            hit = ov >= 0.5 * (ph["end"] - ph["start"])
    res["check"] = {"top1_hits_planted_highlight": hit}
    return res


def task_narration(base, data):
    sys_p = ("あなたは日本語ショート動画のナレーション作家です。字幕と映像メモを読み、"
             "視聴者を引き込む短いナレーションとタイトルを書きます。")
    user = (f"字幕（DeepL翻訳済み）:\n{JA_SUBS}\n\n映像メモ（英語）: {SCENE_NOTES}\n\n"
            "条件: ナレーションは字幕と重複しない補足・ツッコミ中心、全体で100文字以内、2〜3文。"
            "タイトルは25文字以内。")
    res = chat(base, [{"role": "system", "content": sys_p}, {"role": "user", "content": user}], NARRATION_SCHEMA, 400)
    if res["valid_json"]:
        n = res["parsed"].get("narration", "")
        res["check"] = {"narration_chars": len(n), "within_100": len(n) <= 100, "title_chars": len(res["parsed"].get("title", ""))}
    return res


def task_vision(base, data):
    content = [{"type": "text", "text": "These are 4 frames sampled in order from one short clip. Describe the scene in English."}]
    for f in data["frames"]:
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + f}})
    res = chat(base, [{"role": "user", "content": content}], VISION_SCHEMA, 500)
    if res["valid_json"]:
        vt = " ".join(res["parsed"].get("visible_text", [])).upper()
        res["check"] = {"reads_title_SINTEL": "SINTEL" in vt}
    return res


TASKS = {"highlight": task_highlight, "narration": task_narration, "vision": task_vision}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--tasks", default="highlight,narration")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--data", default="/b/testdata")
    ap.add_argument("--out", default="/b/results.jsonl")
    a = ap.parse_args()
    d = Path(a.data)
    data = {
        "transcript": json.loads((d / "transcript.json").read_text()),
        "frames": [base64.b64encode(p.read_bytes()).decode() for p in sorted((d / "frames").glob("*.jpg"))],
    }
    load_s = wait_healthy(a.url)
    print(f"[{a.label}] healthy after {load_s:.0f}s of waiting", flush=True)
    with open(a.out, "a") as out:
        for t in a.tasks.split(","):
            runs = []
            for i in range(a.repeat):
                try:
                    r = TASKS[t](a.url, data)
                except Exception as e:  # record failure, keep going
                    r = {"error": str(e)[:500], "valid_json": False, "wall_s": None}
                r.update({"label": a.label, "task": t, "run": i, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                out.flush()
                runs.append(r)
                print(f"[{a.label}] {t} run{i}: wall={r.get('wall_s')}s pp={r.get('pp_tps')} tg={r.get('tg_tps')} "
                      f"valid={r.get('valid_json')} check={r.get('check')} err={r.get('error', '')}", flush=True)
            warm = [r["wall_s"] for r in runs[1:] if r.get("wall_s")]
            if warm:
                print(f"[{a.label}] {t} median warm wall={statistics.median(warm):.1f}s", flush=True)
            print(f"[{a.label}] {t} sample: {runs[-1].get('raw', '')[:600]}", flush=True)


if __name__ == "__main__":
    main()
