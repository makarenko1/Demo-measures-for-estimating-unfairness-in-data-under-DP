"""
gemini_integration.py - Gemini Integration

Handles communication with Google's Gemini API for generating explanations.
Analyzes problematic tuples to find patterns and common characteristics.

Notes:
- Uses the Gemini Developer API via REST:
  POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
  with header: x-goog-api-key: <API_KEY>
"""

from __future__ import annotations

from typing import Optional
import os
import re
import random
import requests


def _get_gemini_key(api_key: Optional[str] = None) -> Optional[str]:
    """
    Get Gemini API key using provided key or environment variable.
    """
    return (
        api_key
        or os.getenv("GEMINI_API_KEY")
    )


def _gemini_generate_text(*, api_key: str, model: str, system_prompt: str, user_prompt: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }

    # Gemini supports "systemInstruction" (preferred), but to be robust across versions,
    # we also include the system prompt in the user text.
    body = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}],
            }
        ],
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 16000,
        },
    }

    r = requests.post(url, headers=headers, json=body, timeout=60)
    if not r.ok:
        # Keep message concise for UI.
        return f"Error communicating with Gemini: HTTP {r.status_code} {r.text[:300]}"

    data = r.json()
    try:
        candidates = data.get("candidates") or []
        texts: list[str] = []
        for cand in candidates:
            content = (cand or {}).get("content") or {}
            parts = content.get("parts") or []
            for p in parts:
                if isinstance(p, dict) and "text" in p:
                    texts.append(p.get("text") or "")
        out = "".join(texts).strip()
        return out if out else ""
    except Exception:
        return "Could not parse Gemini response"


def _criteria_text(criteria_set) -> str:
    """Render a criteria set as "a independent of b, given c" clauses."""
    if not criteria_set:
        return "(not provided)"
    parts = []
    for triple in criteria_set:
        if not triple:
            continue
        if len(triple) >= 3 and triple[2]:
            parts.append(f"{triple[0]} independent of {triple[1]}, given {triple[2]}")
        else:
            parts.append(f"{triple[0]} independent of {triple[1]}")
    return "; ".join(parts)


# Appended to every release-only explanation so a reader can always tell which of the two
# explanation modes produced the text in front of them.
_DP_ONLY_FOOTER = (
    "\n\n(This explanation was produced from differentially private outputs only — the noisy "
    "scores, their noise scale and the criteria. No records from the dataset were sent.)"
)


def explain_from_dp_release(
    *,
    measure_title: str,
    clicked_label: str,
    bars: list[dict],
    criteria_set=None,
    criterion_description: Optional[str] = None,
    epsilon: Optional[float] = None,
    row_count: Optional[int] = None,
    column_count: Optional[int] = None,
    api_key: Optional[str] = None,
    records_examined: bool = False,
) -> str:
    """Explain an unfairness score using only differentially private outputs.

    The companion path, analyze_unfair_tuples(), sends actual records and so can only be used
    where non-private data is already on display. This one is given nothing but what the demo
    has already released: the noisy score for each criteria set, the exact standard deviation
    of the noise on it, the epsilon it was spent at, the criteria (column names, not values)
    and the dataset's dimensions. Every one of those is already visible in the UI, so the
    explanation adds no disclosure on top of running the measure.

    That restriction changes what the explanation can say. It cannot describe which kinds of
    records drive the unfairness -- that needs the records. What it can do, and what the prompt
    asks for, is read the released numbers properly: compare the criteria sets, and weigh the
    gap between them against the noise, which is possible here because the std is exact rather
    than estimated.

    `bars` is [{"label": str, "value": float, "std": float | None}, ...] for the whole chart.

    `records_examined` is set by the one admin-mode caller that lands here: when the clustering
    heuristic finds nothing worth describing, the records were checked (locally, never sent) and
    simply had no dominant group. Telling the reader they are unavailable would be false there.
    """
    key = _get_gemini_key(api_key)
    if not key:
        return (
            "Gemini explanation is unavailable because the Gemini API key isn't configured for the backend. "
            "Set GEMINI_API_KEY in backend/.env (or as an environment variable) and restart the backend."
        )

    bars_text, context_text = _release_block(bars, epsilon, row_count, column_count)

    prompt = _release_prompt(measure_title, clicked_label, criteria_set, criterion_description,
                             bars_text, context_text, records_examined)

    system_prompt = (
        "You explain differentially private fairness measurements in simple English. "
        "Use short sentences. Avoid jargon. Output one paragraph. "
        "Never invent data you were not given, and never describe individual records. "
        "Be explicit when the privacy noise is too large to draw a conclusion."
    )

    model = os.getenv("GEMINI_EXPLAIN_MODEL", "gemini-2.5-flash")
    text = _gemini_generate_text(api_key=key, model=model, system_prompt=system_prompt, user_prompt=prompt)
    if text.startswith("Error communicating with Gemini"):
        return text
    return text.rstrip() + _DP_ONLY_FOOTER


def _release_block(bars, epsilon, row_count, column_count) -> tuple:
    """Render the DP release as (scores block, dataset context), shared by both prompts.

    Only a few hundred characters, which is why the tuple path can carry it at no real cost.
    """
    lines: list[str] = []
    for bar in bars or []:
        if not isinstance(bar, dict):
            continue
        label = str(bar.get("label", "?"))
        try:
            value = float(bar.get("value", 0.0))
        except (TypeError, ValueError):
            continue
        std = bar.get("std")
        try:
            std = float(std) if std is not None else None
        except (TypeError, ValueError):
            std = None
        if std is not None and std > 0:
            # How many noise standard deviations the score sits above zero. This is the one
            # calibration the model cannot work out on its own but that decides whether a
            # score is evidence of unfairness or just noise.
            lines.append(
                f"- {label}: noisy score {value:.6g}, noise std {std:.6g} "
                f"({value / std:.1f} standard deviations above zero)"
            )
        else:
            lines.append(f"- {label}: noisy score {value:.6g}")
    bars_text = "\n".join(lines) if lines else "(no scores provided)"

    context: list[str] = []
    if epsilon is not None:
        context.append(f"privacy budget epsilon = {epsilon:g} per release")
    if row_count is not None:
        context.append(f"{row_count} rows")
    if column_count is not None:
        context.append(f"{column_count} columns")
    context_text = "; ".join(context) if context else "(not provided)"
    return bars_text, context_text


def _release_prompt(measure_title, clicked_label, criteria_set, criterion_description,
                    bars_text, context_text, records_examined: bool = False) -> str:
    """Prompt for the release-only explanation (no records in the prompt)."""
    return (
        "You are a data scientist reading the output of a differentially private unfairness "
        "measure. You have NO access to the underlying records: everything below is a privatised "
        "release, and you must not invent record-level detail or name groups you were not given.\n\n"
        f"Measure: {measure_title}\n"
        f"The user asked about: {clicked_label}\n"
        f"Fairness criteria: {_criteria_text(criteria_set)}\n"
        f"What the criteria mean: {criterion_description or 'fairness criterion'}\n"
        f"Dataset context: {context_text}\n"
        f"Released scores (Laplace noise, so the std below is exact, not estimated):\n{bars_text}\n\n"
        "Write a short paragraph that: (1) says in plain words what this measure's score means "
        "for the criteria the user asked about; (2) compares the criteria sets and says which "
        "shows more unfairness; (3) judges whether the difference between them is larger than "
        "the privacy noise, using the standard deviations given -- a gap of a few std is real, a "
        "gap within one std could be noise alone; and (4) "
        + ("notes that the contributing records were examined and no group of them stands out "
           "as a dominant source -- do NOT say the records are unavailable. "
           if records_examined else
           "states plainly that identifying which records drive the unfairness is not possible "
           "from private output alone. ")
        + "Reference the attribute names from the criteria. Do not speculate about specific "
        "groups or values."
    )


def analyze_unfair_tuples(
    tuples: list[dict],
    dataset_shape: tuple[int, int],
    criteria_description: str,
    api_key: Optional[str] = None,
    top_n: int = 100,
    unfairness_score: Optional[float] = None,
    release: Optional[dict] = None,
) -> str:
    """
    Use Gemini to analyze unfair tuples and find patterns.

    Args:
        tuples: List of problematic tuples (dicts with column names as keys)
        dataset_shape: (rows, columns) tuple of full dataset
        criteria_description: Human-readable description of the fairness criterion
        api_key: Gemini API key (or None to use GEMINI_API_KEY env var)
        top_n: Number of tuples to analyze
        unfairness_score: Optional scalar unfairness score for heuristic short-circuit
        release: Optional DP release context (bars/epsilon/row_count/column_count/...). When
            given, the answer leads with an interpretation of the released scores and then
            describes the tuple patterns, rather than the patterns alone. It is carried in the
            same call: the release block is a few hundred characters against a tuple list of
            tens of thousands, so it costs nothing measurable in prompt size or latency.

    Returns:
        Explanation of the released scores (when `release` is given) and of the patterns found
        in the unfair tuples.
    """
    analyzed_tuples = list(tuples) if tuples else []

    # Quick, local "is there meaningful clustering?" heuristic (same behavior as before).
    max_prop = 0.0
    try:
        if analyzed_tuples:
            analyzed_for_summary = analyzed_tuples[: min(len(analyzed_tuples), 500)]
            keys = list(analyzed_for_summary[0].keys())
            n = float(len(analyzed_for_summary))
            for k in keys:
                counts: dict[str, int] = {}
                for t in analyzed_for_summary:
                    v = str(t.get(k, ""))
                    counts[v] = counts.get(v, 0) + 1
                if counts:
                    max_prop = max(max_prop, max(counts.values()) / n)
    except Exception:
        max_prop = 1.0

    low_thresh = float(os.getenv("GEMINI_LOW_UNFAIRNESS_THRESHOLD", "0.05"))
    score = float(unfairness_score) if unfairness_score is not None else None
    if score is not None and score < low_thresh and max_prop < 0.30:
        no_clustering = (
            f"Unfairness is low (score ≈ {score:.4f}) and there is no meaningful clustering among the most contributing tuples; "
            "no single group of tuples stands out as a dominant source of unfairness."
        )
        if not release:
            return no_clustering
        # There are no patterns worth a prompt, but the released scores still deserve reading.
        return (
            explain_from_dp_release(**{**release, "api_key": api_key, "records_examined": True})
            .replace(_DP_ONLY_FOOTER, "").rstrip()
            + "\n\n"
            + no_clustering
        )

    key = _get_gemini_key(api_key)
    if not key:
        return (
            "Gemini explanation is unavailable because the Gemini API key isn't configured for the backend. "
            "Set GEMINI_API_KEY in backend/.env (or as an environment variable) and restart the backend."
        )

    # Build compact summaries to help the model describe *types* of tuples (not specific rows).
    # Include ALL columns from the dataset, not just those in the criteria.
    summaries: list[str] = []
    try:
        if analyzed_tuples:
            analyzed_for_summary = analyzed_tuples[: min(len(analyzed_tuples), 500)]
            keys = list(analyzed_for_summary[0].keys())
            n = float(len(analyzed_for_summary))
            for k in keys:
                counts: dict[str, int] = {}
                for t in analyzed_for_summary:
                    v = str(t.get(k, ""))
                    counts[v] = counts.get(v, 0) + 1
                top = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:3]
                top_str = "; ".join([f"{val} ({cnt/int(n)*100:.0f}%)" for val, cnt in top])
                summaries.append(f"- {k}: {top_str}")
    except Exception:
        summaries = []

    summaries_text = "\n".join(summaries[:50])  # Increased from 25 to 50 to show more columns

    # Provide a small sample of tuples (without numbering) purely for context.
    sample_lines = []
    for t in analyzed_tuples[:8]:
        sample_lines.append(", ".join([f"{k}={t.get(k)}" for k in list(t.keys())[:10]]))
    sample_text = "\n".join(sample_lines)

    # Measure key is optional; kept for repair sampling behavior parity.
    measure_key = str(os.getenv("EQUIPRIV_MEASURE_KEY", ""))

    criteria_set = None
    if isinstance(criteria_description, dict) and "criteria_set" in criteria_description:
        criteria_set = criteria_description.get("criteria_set")
        criteria_human = criteria_description.get("description", "")
    else:
        criteria_human = criteria_description

    def _criteria_to_text(cs) -> str:
        if not cs:
            return "(not provided)"
        parts = []
        for triple in cs:
            if not triple:
                continue
            if len(triple) >= 3 and triple[2]:
                parts.append(f"{triple[0]} independent of {triple[1]}, given {triple[2]}")
            else:
                parts.append(f"{triple[0]} independent of {triple[1]}")
        return "; ".join(parts)

    def _is_number(x) -> bool:
        try:
            float(x)
            return True
        except Exception:
            return False

    scored = False
    if analyzed_tuples and isinstance(analyzed_tuples[0], dict) and "score" in analyzed_tuples[0]:
        scored = all(isinstance(t, dict) and _is_number(t.get("score")) for t in analyzed_tuples[: min(50, len(analyzed_tuples))])

    max_tuples = int(os.getenv("GEMINI_MAX_TUPLES", "100"))
    selected = list(tuples) if tuples else []

    if measure_key == "repair_maxsat":
        if len(selected) > max_tuples:
            rng = random.Random(0)
            selected = rng.sample(selected, max_tuples)
        cleaned = []
        for t in selected:
            if isinstance(t, dict):
                t2 = {k: v for k, v in t.items() if k not in ("score", "Score", "_score")}
                cleaned.append(t2)
        selected = cleaned
        scored = False
    else:
        if scored:
            selected = sorted(
                [t for t in selected if isinstance(t, dict) and _is_number(t.get("score"))],
                key=lambda d: float(d.get("score")),
                reverse=True,
            )[:max_tuples]
        else:
            selected = selected[:max_tuples]

    tuple_lines: list[str] = []
    for t in selected:
        if not isinstance(t, dict):
            continue
        items = []
        if scored and "score" in t and _is_number(t.get("score")):
            items.append(f"score={float(t.get('score')):.6g}")
        for k, v in t.items():
            if k == "score":
                continue
            items.append(f"{k}={v}")
        tuple_lines.append(", ".join(items))

    tuples_text = "\n".join(tuple_lines) if tuple_lines else "(no tuples provided)"

    # With a release context the answer covers two things, so say so up front and give the
    # scores their own labelled section. Without one the prompt is exactly as it was.
    release_section = ""
    answer_shape = ""
    if release:
        bars_text, context_text = _release_block(
            release.get("bars"), release.get("epsilon"),
            release.get("row_count"), release.get("column_count"),
        )
        release_section = (
            "\n\nFirst, the differentially private measurement itself. "
            f"Dataset context: {context_text}. "
            "Released scores (Laplace noise, so the std below is exact, not estimated):\n"
            f"{bars_text}\n"
        )
        answer_shape = (
            "Structure the answer in two short parts, each under its own heading. "
            "Part 1, 'What the scores say': what the measure's score means here, which criteria "
            "set shows more unfairness, and whether the gap between them is larger than the "
            "privacy noise -- use the standard deviations given, a gap of a few std is real "
            "while a gap within one std could be noise alone. "
            "Part 2, 'What drives it': the tuple patterns described below. "
        )

    # Assembled from named parts rather than one long implicit concatenation: a conditional
    # placed inside such a concatenation binds looser than the string joins around it and
    # silently splits the whole prompt into two branches, dropping the data block from one of
    # them. Without a release context these parts rejoin into exactly the original prompt.
    intro = (
        "Imagine you are a data scientist trying to distinguish unfairness patterns in the data. "
        "Some measure calculated how unfair are the tuples in a dataset according to some set of (un)fairness criteria, "
        "such that every one of them is of the form: <column 1> independent of <column 2>, given <column 3>. "
        "If there is a score for each tuple, it means that the measure isn't sure that the tuples cause unfairness, "
        "and the higher the score, the higher is the suspected unfairness coming from tuples identical to this one. "
        "If there isn't a score, you can assume that all tuples are equally likely to be unfair. "
        "Your task is to try to understand why the measure flagged these tuples in the dataset: explain unfairness in the dataset "
        "by analyzing ALL available attributes (not just the fairness criteria columns) to find patterns and clustering. "
    )
    shape = answer_shape if release else "Write a short but detailed paragraph on your findings. "
    style = (
        "If there are multiple common traits, display them as an itemized list. "
        "Reference the names of the attributes when talking about them. Do not reference or quote any specific tuple or row. Only describe aggregated patterns and clusters. "
    )
    data_block = (
        f"Following is the fairness criteria set: {_criteria_to_text(criteria_set)}. "
        f"Following is a summary of all attributes in the dataset and their most common values among the flagged tuples:\n{summaries_text}\n"
        f"And following is the list of tuples:\n{tuples_text}"
    )
    prompt = intro + shape + style + release_section + data_block

    system_prompt = (
        "You explain patterns in unfairness in simple English. "
        "Use short sentences. Avoid jargon. "
        + ("Output the two requested parts, each under its own short heading. "
           if release else
           "Output a paragraph, and if listing multiple common traits, use an itemized list. ")
        + "Do not list or number individual tuples. Do not guess beyond the given data."
    )

    model = os.getenv("GEMINI_EXPLAIN_MODEL", "gemini-2.5-flash")

    return _gemini_generate_text(api_key=key, model=model, system_prompt=system_prompt, user_prompt=prompt)


# Backward-compatible alias (some code paths might still call this)
def analyze_unfair_tuples_gpt4(*args, **kwargs) -> str:
    return analyze_unfair_tuples(*args, **kwargs)



# ---------------------------------------------------------------------------
# Writing the explanation a reader is shown
# ---------------------------------------------------------------------------

_EXPLAIN_SYSTEM = (
    "You explain differentially private fairness measurements in simple English. "
    "Use short sentences. Avoid jargon. Output one paragraph. "
    "Never invent data you were not given, and never describe individual records. "
    "Be explicit when the privacy noise is too large to draw a conclusion. "
    "You write for someone who knows their data by its attributes -- its column "
    "names -- and knows nothing about how the measurement works, so you say whether "
    "the data is unfair and which attribute that sits in, and nothing about the "
    "method. You may say what the finding means for them; you may not add a number, "
    "a cause, a mechanism, a recommendation, or any claim about the data that the "
    "input does not already state."
)


_NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _numbers_in(text: str) -> set:
    """Every numeric literal in `text`, as floats rounded to kill formatting noise."""
    out = set()
    for tok in _NUM_RE.findall(text or ""):
        try:
            out.add(round(float(tok), 10))
        except ValueError:
            continue
    return out


def _invented_numbers(original: str, rewrite: str) -> list:
    """Numbers the rewrite states that the original never did.

    One-directional on purpose. Dropping a number is a readability choice ("the
    top three predicates"); introducing one is a fabrication, and in a tool whose
    whole subject is how much to trust a released number, a silently altered
    digit is the worst thing this feature could do. Comparing parsed values
    rather than strings means re-formatting -- 0.0149 as "0.0149", 95% as
    "95 percent" -- does not trip the check.

    It catches invented values, not misplaced ones: a rewrite that moves a real
    number to the wrong sentence passes, because the value was in the original.
    That is the weaker half of the problem and the prompt is what guards it; this
    check exists for the half a prompt cannot guarantee.
    """
    before = _numbers_in(original)
    return sorted(n for n in _numbers_in(rewrite) if n not in before)


def write_explanation(report_text: str, api_key: Optional[str] = None) -> str:
    """Turn a finished DPXPlain explanation into the paragraph the reader is shown.

    NOT OPTIONAL. This runs on every explanation, and its output is what appears
    at the top of the dialog; the DPXPlain table is printed under it as the
    supporting detail. The paragraph therefore has to stand on its own, which is
    why the prompt asks for a verdict-first summary rather than a re-wording.

    FORMAT: one paragraph, three to five sentences, in the house style the Gemini
    explanations used before DPXPlain -- simple English, short sentences, no
    jargon, no headings or lists, and explicit wherever the privacy noise is too
    large to conclude anything. It is a summary of the table below it, so it is
    allowed -- expected -- to drop detail. What it may not do is drop a caveat
    while keeping the claim it qualifies, which is why the prompt tells it to
    drop a predicate rather than present a zero-spanning interval as established.
    It is also told not to restate what the reader can already see on the chart;
    repeating the two scores and the gap is what made earlier versions read as
    though they had said nothing.

    PRIVACY: the input is the output of the DPXPlain mechanisms -- noisy
    influences, a confidence interval and the budget that bought them. It is a
    differentially private release, so handing it to an LLM is post-processing
    (Proposition 2.9 of the DPXPlain paper) and costs no further privacy budget.
    No row, no raw attribute value frequency and no non-private measure value is
    included in what is sent. That is what makes it safe to run unconditionally,
    in admin mode or out of it: the explanation itself is computed locally under
    DP, and only its published form ever reaches a third party.

    CORRECTNESS: the result is checked for numbers the original did not contain,
    and a rewrite that invents one is retried once and then refused. This is not
    hypothetical -- the first model tried here turned a released score of 0.0015
    into 0.0115 while claiming only to have re-worded the text. Because this step
    is now mandatory, a refusal is not a dead end: the caller falls back to the
    locally computed report, which is the same explanation without the prose.
    """
    key = _get_gemini_key(api_key)
    if not key:
        raise RuntimeError(
            "Writing the explanation needs a Gemini API key: set GEMINI_API_KEY in "
            "backend/.env (or as an environment variable) and restart the backend."
        )

    user_prompt = (
        "Below is a differentially private analysis of unfairness in a dataset, produced by "
        "the DPXPlain algorithm.\n\n"
        "Write ONE paragraph of plain English, three or four sentences, for someone who has "
        "not read any of this and does not know how it was computed. They know their data by "
        "its ATTRIBUTES -- the column names -- and by nothing else. Your paragraph is the "
        "whole explanation they get.\n\n"
        "The WHAT WAS COMPARED block ends with a line that begins 'In plain words:'. That "
        "sentence is the comparison already written for you, with the right direction and "
        "the right wording. Open your paragraph with it as it stands. You may attach a "
        "clause to it -- 'and this difference is real', 'but that could be the privacy noise "
        "alone' -- but do not rephrase the comparison itself, do not reverse it, and do not "
        "swap the attributes. In particular keep the phrase 'there is higher disparity'. "
        "Never write 'criteria set 1' or 'criteria set 2', and never the bare form "
        "'A vs B'.\n\n"
        "Say this, and only this:\n"
        "(a) that reading, together with whether the difference is real or could be the "
        "privacy noise alone;\n"
        "(b) how big that disparity actually is, in ONE sentence, from the HOW BIG THE "
        "DISPARITY IS block. Use only the attribute your first sentence named as the higher "
        "one, and give exactly three numbers and no more: its highest group's figure, its "
        "lowest group's figure, and ONE expected-noise figure quoted beside them. Two "
        "groups, not four -- the block lists several and you take the top and the bottom. Name which group "
        "each figure belongs to -- '<attribute> = <value> is <figure>', never 'the highest "
        "group is <figure>', which tells the reader nothing they can act on. Not a noise "
        "figure per group, and not the second attribute's breakdown as well -- the reader "
        "needs to see at a glance that the spread dwarfs the noise, or that it does not, "
        "and a string of noise figures buries precisely that;\n"
        "(b2) ONLY if the text contains a line beginning 'Admin check:' -- that is admin "
        "mode, where the true, non-private figures are yours to use. Fold that one line "
        "into your disparity sentence as a single clause, using its two figures and no "
        "others. It is already written for you: do not hunt for other true values to "
        "compare, do not write a second comparison, and do not give it a sentence of its "
        "own. If there is no 'Admin check:' line, say nothing whatever about true values, "
        "accuracy, or how close anything landed;\n"
        "(c) the ONE attribute the VERDICT names as being behind it, and roughly how much of "
        "the difference goes with it. Name exactly ONE attribute there. The VERDICT often "
        "ends with a count of how many other predicates also cleared zero -- that trailing "
        "sentence is bookkeeping, not an answer. Drop it, and never append 'and X and Y "
        "also stand out' or 'alongside X and Y'. Carrying it over is not faithfulness, it "
        "is the thing that makes the paragraph read like filler, and the runners-up are "
        "gives the reader nothing to act on. Nothing is shown below your paragraph -- it is the "
        "whole explanation -- so there is no list for them to fall back on, and that is a "
        "reason to name the one attribute that matters, not to name four. "
        "If the verdict names none, say plainly that nothing else in the data "
        "accounts for the difference.\n\n"
        "Then stop. Do not add a closing sentence summarising what the reader can now say; "
        "they can read.\n\n"
        "Write about attributes, in the words the dataset uses for them. The reader has never "
        "heard of a predicate, a candidate, a confidence interval, a relative influence, a "
        "rank, a top-k or a phase, and must not meet one here. The text below writes findings "
        "as 'relationship = 0'; that is an attribute and one of its values, so write it as "
        "'the relationship attribute, value 0' -- a plain apposition. Do not write 'where it "
        "is 0' trailing at the end of a clause; it produces sentences that fall apart. Never print a pair of numbers in "
        "brackets as an interval; where the text gives a range, say it in words, such as "
        "'about half of the difference' or 'anywhere from a third of it to all of it'.\n\n"
        "Rules:\n"
        "1. Copy every number you keep digit for digit, from the text below and from "
        "nowhere else. Any digits appearing in these instructions are placeholders in angle "
        "brackets, never values to use. Do not add a number, round one, or recompute one. Dropping numbers is not only allowed, it is usually better. Your "
        "output is checked against the original and rejected if it contains a number the "
        "original does not.\n"
        "2. Never contradict the VERDICT block and never soften it. If it names a cause, your "
        "paragraph names that same attribute; if it says nothing explains the gap, your "
        "paragraph says so and offers no cause at all. Never swap one of those for the "
        "other.\n"
        "3. Keep the uncertainty. If the analysis could not establish something, say so "
        "plainly -- that is the finding, not a flaw to smooth over. Never present an "
        "attribute the text marks as spanning zero, or as not established, as though it were "
        "an established cause; leave it out instead.\n"
        "4. Do not speculate about why an attribute is involved, do not suggest actions, and "
        "attribute nothing to the data that the text below does not already say.\n"
        "5. No preamble such as 'Here is the explanation', no headings, no bullet or numbered "
        "lists. Start with the explanation itself.\n"
        "6. Leave out everything about the method and the display. No count of how many "
        "attributes or candidates were examined, no privacy budget or epsilon, no advice to "
        "raise it or to use a larger dataset, no remark that an ordering is provisional or "
        "that intervals overlap, no name of the measure, and no restating of the two "
        "unfairness scores themselves or the size of the gap between them -- those are on "
        "the chart in front of them. The per-group figures under HOW BIG THE DISPARITY IS "
        "are a different thing and ARE wanted: they are nowhere on the screen. The reader wants "
        "to know whether their data is unfair and where, not how the question was "
        "answered.\n"
        "6a. These words must not appear in your output in any form, even when the text "
        "below uses them: predicate, candidate, interval, confidence interval, relative "
        "influence, rank, top-k, phase, budget, epsilon, DPXPlain. The text says things like "
        "'not one of the 3 predicates has an interval that stays above zero'; the way to "
        "carry that across is 'nothing else in the data stands out as the source' -- full "
        "stop, with no reason attached. Never follow it with 'because...', 'as...' or "
        "'since...': do not explain WHY something could not be established. The reason is "
        "always either a word on this list or a vague remark about the noise, and the "
        "reader was promised an answer about their data, not an account of the method. "
        "Quoting the expected noise as a figure, next to the disparity it should be compared "
        "against, is a different matter and is wanted -- what is banned is offering the "
        "noise as the reason a question could not be answered.\n"
        "7. The two findings are separate: whether the difference is real, and whether any "
        "attribute explains it. A real difference that nothing explains is an ordinary "
        "outcome, not a contradiction -- write it as 'the difference is real, but nothing "
        "else in the data stands out as its source'. Never write that the noise is too large "
        "to draw a conclusion about the difference itself when the text says that difference "
        "is real; that phrase belongs only to the search for a cause.\n\n"
        "--- ANALYSIS ---\n"
        f"{report_text}\n"
        "--- END ---"
    )

    model = os.getenv("GEMINI_EXPLAIN_MODEL", "gemini-2.5-flash")
    last_bad: list = []
    # Three attempts, not two. Nearly every rejection is the model rounding a
    # figure it was told to copy (an interval bound becoming "53.0%"), which a
    # retry fixes; measured over 12 runs, one in twelve still needed a second
    # retry. The strictness is the point and is unchanged -- only the number of
    # chances to get it right.
    for attempt in range(3):
        prompt = user_prompt
        if attempt:
            prompt += (
                "\n\nYour previous attempt was rejected: it contained "
                f"{', '.join(str(n) for n in last_bad)}, which the explanation above does not. "
                "Copy the numbers exactly this time."
            )
        out = _gemini_generate_text(
            api_key=key, model=model, system_prompt=_EXPLAIN_SYSTEM, user_prompt=prompt
        ).strip()
        last_bad = _invented_numbers(report_text, out)
        if not last_bad:
            return out

    raise RuntimeError(
        "The written explanation was refused: it introduced numbers that are not in the "
        f"computed explanation ({', '.join(str(n) for n in last_bad)})."
    )
