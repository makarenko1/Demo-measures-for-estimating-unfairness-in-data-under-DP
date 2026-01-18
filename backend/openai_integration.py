"""
openai_integration.py - OpenAI ChatGPT Integration

Handles communication with OpenAI's ChatGPT API for generating explanations.
Analyzes problematic tuples to find patterns and common characteristics.
"""

from typing import Optional
import os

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
    # Limit tuples to top_n
    analyzed_tuples = tuples[:top_n]

    # Quick, local "is there meaningful clustering?" heuristic.
    # We look for any single attribute value that dominates the unfair tuples.
    # If nothing dominates AND the unfairness score is low, we return a short
    # one-paragraph statement without calling OpenAI.
    max_prop = 0.0
    try:
        if analyzed_tuples:
            keys = list(analyzed_tuples[0].keys())
            n = float(len(analyzed_tuples))
            for k in keys:
                counts: dict[str, int] = {}
                for t in analyzed_tuples:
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
                for t in analyzed_tuples:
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
    
    # Build the prompt for ChatGPT
    score_text = f"Unfairness score: {score:.4f}" if score is not None else "Unfairness score: (not provided)"

    prompt = f"""
You are given a set of tuples that contribute most to an unfairness measure.

Dataset size: {dataset_shape[0]} rows, {dataset_shape[1]} columns
{score_text}
Fairness criterion (human description): {criteria_description}

Aggregate profile of the most contributing tuples (top values per attribute):
{summaries_text}

Small sample (for context only — do NOT cite or enumerate specific tuples in the answer):
{sample_text}

Write EXACTLY ONE paragraph (no lists, no numbering). Use simple English and short sentences. Be concise.

Goal: describe the *types* of tuples that contribute to higher unfairness (e.g., combinations of attribute values / groups), without listing specific tuple IDs or quoting many raw rows.

If the unfairness score is low and you cannot identify meaningful clustering, say explicitly that unfairness is low and there is no meaningful clustering.
"""
    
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
    
    # Limit tuples to top_n
    analyzed_tuples = tuples[:top_n]
    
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
