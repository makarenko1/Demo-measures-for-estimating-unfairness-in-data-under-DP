"""
openai_integration.py - OpenAI ChatGPT Integration

Handles communication with OpenAI's ChatGPT API for generating explanations.
Analyzes problematic tuples to find patterns and common characteristics.
"""

from typing import Optional
import os
import random

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


def get_openai_client(api_key: Optional[str] = None) -> Optional[OpenAI]:
    """
    Get OpenAI client using provided key or environment variable
    
    Args:
        api_key: Optional API key (takes precedence over environment variable)
        
    Returns:
        OpenAI client or None if no key available
    """
    key = api_key or os.getenv("OPENAI_API_KEY")
    
    if not key:
        return None
    
    if OpenAI is None:
        raise ImportError("openai package not installed. Install with: pip install openai")
    
    return OpenAI(api_key=key)


def analyze_unfair_tuples(
    tuples: list[dict],
    dataset_shape: tuple[int, int],
    criteria_description: str,
    api_key: Optional[str] = None,
    top_n: int = 100,
    unfairness_score: Optional[float] = None,
) -> str:
    """
    Use ChatGPT to analyze unfair tuples and find patterns
    
    Sends the top N problematic tuples to ChatGPT and asks it to:
    1. Identify common characteristics
    2. Find clustering/grouping patterns
    3. Explain what these tuples have in common
    
    Args:
        tuples: List of problematic tuples (dicts with column names as keys)
        dataset_shape: (rows, columns) tuple of full dataset
        criteria_description: Human-readable description of the fairness criterion
        api_key: OpenAI API key
        top_n: Number of tuples to analyze
        
    Returns:
        String explanation of patterns found in unfair tuples
    """
    # We want to consider tuples from *all* fairness criteria before selecting.
    analyzed_tuples = list(tuples) if tuples else []

    # Quick, local "is there meaningful clustering?" heuristic.
    # We look for any single attribute value that dominates the unfair tuples.
    # If nothing dominates AND the unfairness score is low, we return a short
    # one-paragraph statement without calling OpenAI.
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
        # If anything goes wrong computing the heuristic, fall back to OpenAI
        max_prop = 1.0

    low_thresh = float(os.getenv("OPENAI_LOW_UNFAIRNESS_THRESHOLD", "0.05"))
    score = float(unfairness_score) if unfairness_score is not None else None
    if score is not None and score < low_thresh and max_prop < 0.30:
        return (
            f"Unfairness is low (score ≈ {score:.4f}) and there is no meaningful clustering among the most contributing tuples; "
            "no single group of tuples stands out as a dominant source of unfairness."
        )

    client = get_openai_client(api_key)

    if not client:
        # Keep this concise (one paragraph) for UI display.
        return (
            "ChatGPT explanation is unavailable because the OpenAI API key isn't configured for the backend. "
            "Set OPENAI_API_KEY in backend/.env (or as an environment variable) and restart the backend."
        )

    # Build compact summaries to help the model describe *types* of tuples (not specific rows).
    # We compute the most common values per column.
    summaries: list[str] = []
    try:
        if analyzed_tuples:
            keys = list(analyzed_tuples[0].keys())
            n = float(len(analyzed_tuples))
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

    summaries_text = "\n".join(summaries[:25])

    # Provide a small sample of tuples (without numbering) purely for context.
    sample_lines = []
    for t in analyzed_tuples[:8]:
        sample_lines.append(", ".join([f"{k}={t.get(k)}" for k in list(t.keys())[:10]]))
    sample_text = "\n".join(sample_lines)

    # --- Build the prompt for ChatGPT (EquiPriv) ---
    # We accept either:
    #  - scored tuples: each tuple dict may include a numeric 'score' field
    #  - unscored tuples: no score field (treat all equally likely)
    #
    # For repair, callers should pass measure_key='repair_maxsat' and the tuples should be
    # the symmetric difference D Δ D_R (flagged tuples). In that case we do NOT include
    # scores (repair's "score" is just the number of flagged tuples).
    measure_key = str(os.getenv("EQUIPRIV_MEASURE_KEY", ""))  # optional fallback

    # Prepare criteria set text (caller may pass in the criteria_description as the set, but prefer explicit list)
    criteria_set = None
    if isinstance(criteria_description, dict) and "criteria_set" in criteria_description:
        # backward-compatible hack: allow passing {"criteria_set": ..., "description": ...}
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

    # Determine whether tuples are scored
    scored = False
    if analyzed_tuples and isinstance(analyzed_tuples[0], dict) and "score" in analyzed_tuples[0]:
        scored = all(isinstance(t, dict) and _is_number(t.get("score")) for t in analyzed_tuples[: min(50, len(analyzed_tuples))])

    # Select up to 500 tuples:
    max_tuples = int(os.getenv("OPENAI_MAX_TUPLES", "100"))
    selected = list(tuples) if tuples else []

    if measure_key == "repair_maxsat":
        # For repair: ignore scores, sample randomly.
        # Caller should provide only flagged tuples (D Δ D_R).
        if len(selected) > max_tuples:
            rng = random.Random(0)
            selected = rng.sample(selected, max_tuples)
        # strip any score-like fields
        cleaned = []
        for t in selected:
            if isinstance(t, dict):
                t2 = {k: v for k, v in t.items() if k not in ("score", "Score", "_score")}
                cleaned.append(t2)
        selected = cleaned
        scored = False
    else:
        if scored:
            # top 500 by score
            selected = sorted(
                [t for t in selected if isinstance(t, dict) and _is_number(t.get("score"))],
                key=lambda d: float(d.get("score")),
                reverse=True,
            )[:max_tuples]
        else:
            selected = selected[:max_tuples]

    # Format tuples list for the prompt (compact, one tuple per line)
    tuple_lines: list[str] = []
    for t in selected:
        if not isinstance(t, dict):
            continue
        items = []
        # Put score first if present and we're using scores
        if scored and "score" in t and _is_number(t.get("score")):
            items.append(f"score={float(t.get('score')):.6g}")
        for k, v in t.items():
            if k == "score":
                continue
            items.append(f"{k}={v}")
        tuple_lines.append(", ".join(items))

    tuples_text = "\n".join(tuple_lines) if tuple_lines else "(no tuples provided)"

    prompt = (
        "Imagine you are a data scientist trying to distinguish unfairness patterns in the data. "
        "Some measure calculated how unfair are the tuples in a dataset according to some set of (un)fairness criteria, "
        "such that every one of them is of the form: <column 1> independent of <column 2>, given <column 3>. "
        "If there is a score for each tuple, it means that the measure isn't sure that the tuples cause unfairness, "
        "and the higher the score, the higher is the suspected unfairness coming from tuples identical to this one. "
        "If there isn't a score, you can assume that all tuples are equally likely to be unfair. "
        "Your task is to try to understand why the measure flagged these tuples in the dataset: explain unfairness in the dataset "
        "by clustering similar tuples together and finding patterns. Write a short but detailed paragraph on your findings. "
        "Reference the names of the attributes when talking about them. Do not reference or quote any specific tuple or row. Only describe aggregated patterns and clusters. "
        f"Following is the fairness criteria set: {_criteria_to_text(criteria_set)}. "
        f"And following is the list of tuples:\n{tuples_text}"
    )


    # Use OpenAI (not Anthropic). Prefer the modern Responses API when available,
    # and fall back to chat.completions for older SDKs.
    model = os.getenv("OPENAI_EXPLAIN_MODEL", "gpt-4o-mini")

    system_prompt = (
        "You explain patterns in unfairness in simple English. "
        "Use short sentences. Avoid jargon. "
        "Output exactly one paragraph. "
        "Do not list or number individual tuples. Do not guess beyond the given data."
    )

    try:
        # Newer OpenAI python SDKs expose client.responses
        if hasattr(client, "responses"):
            resp = client.responses.create(
                model=model,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                max_output_tokens=900,
            )
            # The SDK provides a convenient output_text property
            text = getattr(resp, "output_text", None)
            if text:
                return text

        # Fallback: Chat Completions
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            max_tokens=900,
            temperature=0.4,
        )

        if resp.choices and len(resp.choices) > 0:
            return resp.choices[0].message.content or ""

        return "Could not parse ChatGPT response"

    except Exception as e:
        return f"Error communicating with OpenAI: {str(e)}"


def analyze_unfair_tuples_gpt4(
    tuples: list[dict],
    dataset_shape: tuple[int, int],
    criteria_description: str,
    api_key: Optional[str] = None,
    top_n: int = 100,
) -> str:
    """
    Alternative version using OpenAI's GPT-4 API (instead of Anthropic)
    
    Args:
        tuples: List of problematic tuples
        dataset_shape: Dataset dimensions
        criteria_description: Fairness criterion description
        api_key: OpenAI API key
        top_n: Number of tuples to analyze
        
    Returns:
        String explanation of patterns found
    """
    client = get_openai_client(api_key)
    
    if not client:
        return "Explanation unavailable: OpenAI API key not provided."
    
    # We want to consider tuples from *all* fairness criteria before selecting.
    analyzed_tuples = list(tuples) if tuples else []
    
    # Format tuples as readable text
    tuples_text = "\n".join([
        f"Tuple {i+1}: {', '.join(f'{k}: {v}' for k, v in t.items())}"
        for i, t in enumerate(analyzed_tuples[:20])
    ])
    
    if len(analyzed_tuples) > 20:
        tuples_text += f"\n... and {len(analyzed_tuples) - 20} more tuples"
    
    prompt = f"""
I have {len(analyzed_tuples)} tuples from a dataset of {dataset_shape[0]} rows that violate this fairness criterion:
{criteria_description}

Examples of problematic tuples:
{tuples_text}

What do these tuples have in common? Find clustering patterns and explain the unfairness in 2-3 paragraphs.
"""
    
    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=1024,
            temperature=0.5
        )
        
        if response.choices and len(response.choices) > 0:
            return response.choices[0].message.content
        
        return "Could not parse response"
        
    except Exception as e:
        return f"Error with ChatGPT: {str(e)}"
