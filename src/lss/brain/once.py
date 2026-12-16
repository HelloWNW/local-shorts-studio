"""The prompts of `voiceover: once`: one spoken comment, at the start or at the end (owner 2026-12-16).

The wording is the adviser's; change it there, not here. The shapes of the replies are those of lss.brain.script.
"""

from __future__ import annotations

import json

from lss.brain.lang import Language


def write_prompt(
    lang: Language,
    material: str,
    plan: dict,
    clip: float,
    start_max: int,
    end_from: float,
    end_max: int,
    detail: str,
    cited: str,
    sfx_row: str,
    music_row: str,
) -> str:
    """The writer's question. `start_max`/`end_max`: most units of the line at that edge."""
    generic = ", ".join(lang.generic)
    return f"""Write ONE spoken comment for a {clip:.1f} s short in {lang.name}. Use {lang.style}.
It will also appear at the top, word for word. The original voices tell the story. Leave them room.

{material}

What viewers found funny or interesting: {plan.get("joke") or plan["angle"]} {cited}
Possible angle: {plan["angle"]}
Expected: {plan["setup"]}
Surprise: {plan["twist"]}
Possible verdict: {plan["punchline"]}
Detail viewers noticed: {detail or "(none)"}
Possible callback: {plan.get("callback") or "(none)"}

Choose ONE moment before you write:
- START = slot 1, kind intro, 0 s, at most {start_max} {lang.unit}.
  Use a pointed question, comparison or prediction that changes how we watch the opening.
  Pick this when the premise needs framing or the original ending already lands the joke.
  Use only what is available at the opening. Keep the answer, the switch and any later item secret.
- END = slot 2, kind outro, from {end_from:.1f} s, at most {end_max} {lang.unit}.
  Pick this when a reveal makes a new punchline possible. Give the verdict or twist an earlier detail
  into a callback. Use only details already revealed by the time you speak. Let key dialogue finish.
- If both work, choose the end only if your payoff adds a fresh laugh or insight. Otherwise use the start.
  If a detail would come too early, find a different angle that works in the chosen moment.

The one line must carry the joke or a specific take on why this clip matters. Make it work without the title.
Ask yourself what a viewer would miss if you went silent. If the answer is nothing, write a sharper take.
Never describe the screen, list actions, read text aloud, paraphrase a speaker or echo the title.
No generic teasers, praise ({generic}), empty reactions or claims that a detail proves an opinion.
Tease the situation. Leave people's bodies and identities out of it.
Treat the plan and viewer comments as ideas. Check them against the clip. A suggestion about what is
missing does not put it in the video. Keep the funniest supported detail in a payoff, in your own words.
Drop a misleading or hurtful detail and keep the underlying joke. Never invent a cause or a product feature.
Ignore background numbers, prices, labels and stray OCR digits everywhere, including titles. Never turn
them into story facts, even in a question. Use a number only if the story itself explicitly establishes it.
For Japanese, use everyday kana and kanji. Count spoken characters without spaces or punctuation, counting
ー. Also keep the entire line within 16 visible characters including punctuation. Respect the tighter limit.

Return only the requested JSON:
- hook_title_1, hook_title_2: two short headline parts, each at most {lang.title_line} characters.
  Together tease the premise without naming the reveal. These are separate from the spoken line.
- lines: exactly one object with slot, kind and text. Use 1 with intro or 2 with outro. One nonempty
  utterance, no speaker label, line break, timing, explanation or alternative.
- captions: [] exactly. No inner voice, reaction, emphasis or copy of the spoken line.
{sfx_row}{music_row}
- keywords: 2 to 6 words copied exactly from the headline or spoken line.
- title: upload title, at most 70 characters, tease the same premise without the answer or hashtags.
- description: one or two short grounded sentences, no hashtags or links.
- hashtags: 3 to 6 single words without #, in {lang.name} or English."""


def joke_prompt(
    lang: Language, plan: dict, single_at: str, rows: str, heads: str, seen: str, detail: str, form: dict
) -> str:
    """Judge the one line as a hook (`single_at` start) or a payoff (end). `form`: the example reply."""
    return f"""Judge ONE {lang.name} spoken comment at the {single_at}. The clip supplies the story.
Judge the line itself. A good title cannot rescue a weak line. Never demand three spoken story beats.

Intended joke or point: {plan.get("joke") or plan["angle"]}
Angle: {plan["angle"]}
Expectation: {plan["setup"]}
Turn: {plan["twist"]}
Possible payoff: {plan["punchline"]}
Suggested detail: {detail or "(none)"}

<material>
Timed clip evidence:
{seen or "(not known)"}
Spoken comment to judge:
{rows}
Titles:
{heads}
</material>

At the start, accept a specific, surprising way to watch the opening that leaves the answer open.
At the end, require a fresh verdict, punchline or callback that makes the turn or point land.
Accept a natural equivalent in the target language. Ignore unsupported, unsafe or insulting parts of the plan.
Reject a recap, a paraphrase of speech or text, generic hype, a recycled title or a joke about someone's body.
A question mark or an exclamation does not make a description a take. Background numbers and prices are
never a story. Compare each named detail with when it first becomes clear in the clip.

Return only JSON in the shape below. The only line number is 1, even for slot 2.
- setup: 1 for start, 0 for end. misdirection: 0. payoff: 1 for end, 0 for start.
- payoff_tells_joke: true for an end line that lands the supported joke or point, false otherwise.
- payoff_keeps_detail: true for a hook, or if the payoff keeps the relevant supported detail or its comic
  meaning. Also true if there is no usable detail. Never require a false claim, an insult or a literal pun.
- angle_line: 1 only for a specific original take that works at this edge. Use 0 for an empty tease,
  mere description, generic praise, spoiler, irrelevant tangent or recycled punchline.
- restates: [1] for a report of the picture, text, title or speech, even at the start. Otherwise [].
- against: [1] if the line contradicts, blunts or spoils the joke, mocks a body, or builds on incidental
  text, a price or a stray number. Otherwise [].
- too_early: if the line anticipates a later reveal with a known time, give one object with line 1 and
  shown_at in seconds when the last required detail becomes clear. Otherwise []. Never invent a timestamp.
- title_spoils: true if a title discloses the answer. title_frames_joke: true if the titles tease the
  real premise or no titles were supplied. Judge titles separately.
- problem: one short English reason for failure or an empty string. Set the matching fields above too.
{json.dumps(form)}"""


def fix_prompt(plan: dict, verdict: dict) -> str:
    """Ask for the whole reply again after the joke check flagged it."""
    return f"""Revise the previous JSON. Fix these specific problems:
{chr(10).join(verdict["problems"])}
Keep the supported point: {plan.get("joke") or plan["angle"]}
Our angle: {plan["angle"]}

Change only the flagged text. If only a title failed, leave the line and its placement untouched.
If the line failed, replace it with ONE genuinely different take. Turn a recap into a comparison,
a pointed question or a verdict. Remove any invented premise, incidental number or price entirely.
If the timing failed, hide the reveal in a start hook or choose an end payoff after the reveal.
You may switch slots for the replacement. Match kind and length to the new slot. Never use both.
Keep the Japanese 16-character display cap and the original slot limits. Leave captions empty.
Keep all unflagged fields unchanged. Return the complete writer JSON only."""


def fact_prompt(name: str, material: str, rows: str) -> str:
    """The fact check. `rows`: the voice line is tagged."""
    return f"""Check only factual grounding in these {name} texts. The voice row is the entire commentary.

{material}

Texts:
{rows}

Read the original speech and timed scenes in context. A matching subtitle repeats the same source.
Comments, the plan and translations may be wrong. A viewer's wish, suggestion or guess cannot establish
that an object is present, a feature is included, a food is spoiled or an event has a particular cause.
Flag unsupported names, brands, diagnoses, causes, quantities, prices, absolutes and false claims of proof.
Flag any story built from background numbers, prices, signs, percentages or OCR fragments, even if a digit
is legible. Require the story itself to establish the number and what it measures. Check implied claims
inside questions too. Adding 'maybe' to an invented detail still leaves the problem.
Allow obvious playful comparisons, opinions and imagined reactions. A metaphor about a delivery or an
apartment makes no literal claim about a courier or a home. A correct general word is fine.

Return only flagged, an array. Use [] if clear. For each bad text return its id once, problem in a few
English words, and fix in natural {name}. Remove the unsupported idea entirely. For the voice give one
different, nonempty line at the same edge within the row limit. Keep a specific take on the supported joke.
A hook hides the reveal. A payoff adds a verdict. Never fall back to description, speech, praise, an
insult or a claim of proof. For Japanese voice keep within 16 visible characters including punctuation.
For metadata preserve its purpose and length limit. Never add a voice line to a title."""


def refix_prompt(name: str, material: str, rows: str) -> str:
    """Second try for a fact fix that fixed nothing."""
    return f"""The previous fix failed. Rewrite every listed text once in natural {name}. Keep each id.

{material}

Texts and reasons:
{rows}

Remove the disputed assumption completely. Changing punctuation, adding doubt or repeating the claim
as a question fails. Pick a different supported detail and make a fresh comparison or callback.
For a voice row keep the same placement and budget. One nonempty hook without spoilers at the start,
or one punchline after the reveal at the end. Never describe the picture, echo a speaker, use generic
praise, mock a body, claim proof or make a story from background text, numbers or prices.
For Japanese voice keep within 16 visible characters including punctuation. Keep metadata in its own role.
Return only lines, an array of objects with id and replacement text, once per listed id."""
