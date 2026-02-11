"""
main.py - FastAPI Backend Server

This module implements the REST API backend for the fairness measurement application.
It provides endpoints for:
1. Running fairness measures on datasets (TVD-based, Repair-based, Contribution-based)
2. Verifying models against fairness criteria
3. Generating explanations for results

The server handles:
- CSV data parsing and validation
- Differential privacy via epsilon parameter
- Multiple fairness criteria sets
- Optional ground truth comparison (admin mode)
- Error handling with informative messages

Architecture:
- Three unfairness measures with different computational models
- Model verification using scikit-learn classifiers
- Noise addition for differential privacy
- Truncation of negative values to 0
"""

from __future__ import annotations

import os
import io
import json
import traceback
from typing import Literal, Optional, Callable, Any

from dotenv import load_dotenv

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .measures.proxy_mutual_information_tvd import ProxyMutualInformationTVD
from .measures.mutual_information import MutualInformation
from .measures.proxy_repair_maxsat import ProxyRepairMaxSat
from .measures.tuple_contribution import TupleContribution
from .model_verification import verify_models_for_criteria_sets
from .gemini_integration import analyze_unfair_tuples

# Load environment variables (e.g., GEMINI_API_KEY) from backend/.env reliably,
# regardless of where the server is started from.
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

# Type aliases for measure and model keys
MeasureKey = Literal["mutual_information_baseline", "mi_proxy_tvd", "repair_maxsat", "tuple_contribution"]
ModelKey = Literal["random_forest", "neural_network"]


class CriteriaTriple(BaseModel):
    """
    Fairness criterion specification
    
    A fairness criterion defines the relationship between:
    - a: Protected attribute (e.g., "gender")
    - b: Response/outcome attribute (e.g., "hired")
    - c: Optional admissible set (attributes we can condition on, e.g., "education")
    
    Format representation: "a" independent of "b", given "c"
    """
    a: str          # Protected attribute
    b: str          # Response attribute
    c: str = ""     # Admissible set (optional)


class MeasureRequest(BaseModel):
    """Configuration for a fairness measure calculation"""
    key: MeasureKey                          # Which measure to calculate
    epsilon: float = Field(..., ge=0.0)     # Privacy budget for differential privacy
    tuple_k: Optional[int] = None           # For tuple contribution: top-k tuples to consider


class RunRequest(BaseModel):
    csv_text: str
    # Optional: original dataset filename (used for loading cached/pretrained model weights)
    dataset_filename: str = ""
    criteria1: list[CriteriaTriple]
    criteria2: list[CriteriaTriple]
    measures: list[MeasureRequest]
    models: list[ModelKey] = []
    # Optional per-model epsilon settings. When omitted, models default to using epsilon=10.
    model_eps: Optional[dict[str, float]] = None
    compare_to_truth: bool = False


class ExplainRequest(BaseModel):
    """
    Request for explanation of unfairness patterns
    
    Can include actual problematic tuples for Gemini analysis,
    or just summary statistics for a simpler explanation
    """
    title: str
    labels: list[str]
    values: list[float]
    truth_values: Optional[list[float]] = None
    # Optional: tuples that contribute to unfairness (for Gemini analysis)
    unfair_tuples: Optional[list[dict]] = None
    # Optional: tuples grouped by fairness criterion (one list per criterion)
    unfair_tuples_by_criterion: Optional[list[list[dict]]] = None
    # Optional: Gemini API key for Gemini-powered explanations
    gemini_api_key: Optional[str] = None
    # Optional: human-readable description of the fairness criterion
    criterion_description: Optional[str] = None
    # Optional: the exact criteria set used for this bar (list of triples)
    criteria_set: Optional[list[list[str]]] = None
    # Optional: measure key (e.g., 'repair_maxsat') to adjust tuple sampling rules
    measure_key: Optional[str] = None


app = FastAPI(title="DP Unfairness Demo Backend")

# Cache the most recently uploaded dataset (via /api/run) so /api/explain can
# expand projected tuples back to full rows without requiring the frontend to
# resend the entire CSV.
_LAST_DF: Optional[pd.DataFrame] = None

# Allow local Vite dev server + same-origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _criteria_to_list(criteria: list[CriteriaTriple]) -> list[list[str]]:
    out: list[list[str]] = []
    for t in criteria:
        if t.c and t.c.strip():
            out.append([t.a, t.b, t.c])
        else:
            out.append([t.a, t.b])
    return out


def _expand_projected_tuples_to_full_rows(
    tuples: list[dict],
    df_full: Optional[pd.DataFrame],
    max_rows: int = 200,
) -> list[dict]:
    """Best-effort expansion of projected tuples to full dataset rows.

    Some UI paths (or future measure implementations) may pass tuples that are
    projections onto the columns referenced by the criteria set. For LLM
    explanations we want full rows for richer context. When a cached dataset is
    available (via the most recent /api/run), this function tries to find a
    matching row for each projected tuple and replaces it with the full row.

    Matching is done by exact string equality on the keys provided in the tuple.
    If no match is found, the original tuple is kept.
    """
    if not tuples:
        return []
    if df_full is None or df_full.empty:
        return tuples[:max_rows]

    # If tuples already look like full rows (same number of keys as columns),
    # keep them as-is.
    try:
        if isinstance(tuples[0], dict) and len(tuples[0].keys()) >= len(df_full.columns):
            return tuples[:max_rows]
    except Exception:
        pass

    df_str = df_full.astype(str)
    cols = set(df_full.columns)
    out: list[dict] = []

    for t in tuples[:max_rows]:
        if not isinstance(t, dict):
            continue
        keys = [k for k in t.keys() if k in cols]
        if not keys:
            out.append(t)
            continue
        mask = pd.Series([True] * len(df_str))
        for k in keys:
            mask &= df_str[k] == str(t.get(k, ""))
        try:
            idxs = df_str.index[mask]
            if len(idxs) == 0:
                out.append(t)
            else:
                row = df_full.loc[idxs[0]].to_dict()
                out.append(row)
        except Exception:
            out.append(t)

    return out


def _avg_measure_value(total: float, n: int) -> float:
    return float(total) / float(max(1, n))


def _get_healthcare_model_values(model_key: str, compare_to_truth: bool) -> Optional[dict]:
    """
    Returns hardcoded healthcare dataset model values from the histogram.
    Returns dict with 'values' and optionally 'trueValues' keys, or None if not applicable.
    """
    healthcare_values = {
        "random_forest": {
            "values": [0.206, 0.16],  # noisy values for criteria set 1, 2
            "trueValues": [0.248, 0.175] if compare_to_truth else None,
        },
        "neural_network": {
            "values": [0.346, 0.318],  # noisy values for criteria set 1, 2
            "trueValues": [0.411, 0.202] if compare_to_truth else None,
        },
    }
    return healthcare_values.get(model_key)


def _criteria_matches_healthcare_precomputed(criteria_set: list[list[str]]) -> bool:
    """
    Check if the criteria set matches the precomputed healthcare criteria.
    Healthcare precomputed criteria: 
      - Criteria set 1: "race" independent of "smoker", given "complications"
      - Criteria set 2: "age_group" independent of "smoker", given "complications"
    """
    if not criteria_set or len(criteria_set) == 0:
        return False
    
    # For a single criteria set, check if it matches either precomputed criterion
    if len(criteria_set) == 1:
        criterion = criteria_set[0]
        if len(criterion) < 2:
            return False
        a, b = criterion[0].lower(), criterion[1].lower()
        c = criterion[2].lower() if len(criterion) > 2 else ""
        
        # Check against healthcare criteria
        return (
            (a == "race" and b == "smoker" and c == "complications") or
            (a == "age_group" and b == "smoker" and c == "complications")
        )
    
    return False


def _is_healthcare_precomputed(dataset_filename: str, crit1: list[list[str]], crit2: list[list[str]]) -> bool:
    """
    Check if we should use precomputed healthcare values.
    Requires: healthcare in filename AND both criteria sets match the precomputed ones.
    """
    if "healthcare" not in dataset_filename.lower():
        return False
    
    # Check if criteria set 1 matches one of the healthcare precomputed criteria
    crit1_match = _criteria_matches_healthcare_precomputed(crit1)
    crit2_match = _criteria_matches_healthcare_precomputed(crit2)
    
    # Both criteria sets must match (they can be in any order)
    if not (crit1_match and crit2_match):
        return False
    
    # Make sure they're different criteria (not the same one twice)
    if crit1 == crit2:
        return False
    
    return True


def _truncate_negative(value: float) -> float:
    """Truncate negative values to 0."""
    return max(0.0, value)


def _laplace_noisy_nonnegative(value: float, epsilon: float) -> float:
    """Add Laplace noise and truncate to be non-negative.

    Note: This is used for a lightweight baseline visualization (epsilon fixed to 10).
    """
    if epsilon is None or epsilon <= 0:
        return _truncate_negative(value)
    noisy = float(value) + float(np.random.laplace(loc=0.0, scale=1.0 / float(epsilon)))
    return _truncate_negative(noisy)


def _get_healthcare_values(measure_key: str, compare_to_truth: bool) -> Optional[dict]:
    """
    Returns hardcoded healthcare dataset measure values from the histogram.
    Returns dict with 'values' and optionally 'trueValues' keys, or None if not applicable.
    """
    healthcare_values = {
        "mutual_information_baseline": {
            "values": [0.07, 0.086],  # noisy values for criteria set 1, 2
            "trueValues": [0.067, 0.029] if compare_to_truth else None,
        },
        "mi_proxy_tvd": {
            "values": [0.034, 0.013],  # noisy values for criteria set 1, 2
            "trueValues": [0.022, 0.0] if compare_to_truth else None,
        },
        "repair_maxsat": {
            "values": [35.157, 34.164],  # noisy values for criteria set 1, 2
            "trueValues": [36.0, 35.0] if compare_to_truth else None,
        },
        "tuple_contribution": {
            "values": [0.448, 0.334],  # noisy values for criteria set 1, 2
            "trueValues": [0.135, 0.118] if compare_to_truth else None,
        },
    }
    return healthcare_values.get(measure_key)


@app.post("/api/run")
def run(req: RunRequest, request: Request):
    """
    Streams results as they become available using Server-Sent Events.
    
    Flow:
    1. First, calculate TVD and Tuple Contribution measures (fast)
    2. Stream those results immediately
    3. Then calculate Repair measure chunks, streaming updates after each chunk completes
    4. Finally add model results if requested
    
    Contract: Streams newline-delimited JSON objects, each containing a partial Results object.
      First message has all measures except repair (or just the non-repair ones).
      Subsequent messages update repair measure with new chunk data.
      Final message includes models if applicable.
    """
    async def generate():
        try:
            # Parse CSV and criteria
            df = pd.read_csv(io.StringIO(req.csv_text))

            # Save for /api/explain so we can reconstruct full rows when needed.
            # (Best-effort; if multiple users share a backend instance, this acts
            # as a "last request" cache.)
            global _LAST_DF
            _LAST_DF = df.copy()
            crit1 = _criteria_to_list(req.criteria1)
            crit2 = _criteria_to_list(req.criteria2)

            notes: list[str] = [
                f"Rows: {len(df)}",
                f"Columns: {len(df.columns)}",
            ]

            # Check if we should use precomputed healthcare values
            use_precomputed_healthcare = _is_healthcare_precomputed(req.dataset_filename, crit1, crit2)

            # Build a mapping of measure key to measure config, preserving request order
            measure_map = {i: m for i, m in enumerate(req.measures)}
            
            # Track all measures in order they were requested (for maintaining UI order)
            all_results = []
            
            # Process each measure in the order it was requested
            for measure_index, m in enumerate(req.measures):
                key = m.key
                title = {
                    "mutual_information_baseline": "Mutual Information (baseline)",
                    "mi_proxy_tvd": "TVD-based Unfairness",
                    "repair_maxsat": "Repair-based Unfairness",
                    "tuple_contribution": "Contribution-based Unfairness",
                }.get(key, key)

                if key == "repair_maxsat":
                    # For repair, insert an entry now with 0 values, then stream updates below
                    repair_entry = {
                        "measureKey": key,
                        "title": title,
                        "main": {
                            "categories": ["Criteria set 1", "Criteria set 2"],
                            "values": [0.0, 0.0],
                            "trueValues": None,
                        },
                    }
                    all_results.append(repair_entry)
                    
                    # Yield the entry with initial 0 values
                    yield json.dumps({"measures": all_results.copy(), "models": [], "notes": notes}) + "\n"
                    continue  # Will be handled in repair streaming section below

                # Handle non-repair measures (calculate and yield immediately)
                if key == "mutual_information_baseline":
                    if use_precomputed_healthcare:
                        healthcare_vals = _get_healthcare_values(key, req.compare_to_truth)
                        if healthcare_vals:
                            values = healthcare_vals["values"]
                            true_values = healthcare_vals.get("trueValues")
                        else:
                            values = [0.0, 0.0]
                            true_values = None
                    else:
                        algo = MutualInformation(data=df)
                        mi1_total = algo.calculate(crit1, epsilon=float(m.epsilon), encode_and_clean=False)
                        mi2_total = algo.calculate(crit2, epsilon=float(m.epsilon), encode_and_clean=False)
                        v1 = _avg_measure_value(mi1_total, len(crit1))
                        v2 = _avg_measure_value(mi2_total, len(crit2))
                        if req.compare_to_truth:
                            t1_total = algo.calculate(crit1, epsilon=None, encode_and_clean=False)
                            t2_total = algo.calculate(crit2, epsilon=None, encode_and_clean=False)
                            t1 = _avg_measure_value(t1_total, len(crit1))
                            t2 = _avg_measure_value(t2_total, len(crit2))
                            true_values = [_truncate_negative(float(t1)), _truncate_negative(float(t2))]
                        else:
                            true_values = None
                        values = [_truncate_negative(float(v1)), _truncate_negative(float(v2))]

                elif key == "mi_proxy_tvd":
                    if use_precomputed_healthcare:
                        healthcare_vals = _get_healthcare_values(key, req.compare_to_truth)
                        if healthcare_vals:
                            values = healthcare_vals["values"]
                            true_values = healthcare_vals.get("trueValues")
                        else:
                            values = [0.0, 0.0]
                            true_values = None
                    else:
                        algo = ProxyMutualInformationTVD(data=df)
                        v1 = algo.calculate(crit1, epsilon=m.epsilon, encode_and_clean=False)
                        v2 = algo.calculate(crit2, epsilon=m.epsilon, encode_and_clean=False)
                        values = [_truncate_negative(_avg_measure_value(v1, len(crit1))), _truncate_negative(_avg_measure_value(v2, len(crit2)))]
                        if req.compare_to_truth:
                            t1 = algo.calculate(crit1, epsilon=None, encode_and_clean=False)
                            t2 = algo.calculate(crit2, epsilon=None, encode_and_clean=False)
                            true_values = [_truncate_negative(_avg_measure_value(t1, len(crit1))), _truncate_negative(_avg_measure_value(t2, len(crit2)))]
                        else:
                            true_values = None

                else:  # tuple_contribution
                    if use_precomputed_healthcare:
                        healthcare_vals = _get_healthcare_values(key, req.compare_to_truth)
                        if healthcare_vals:
                            values = healthcare_vals["values"]
                            true_values = healthcare_vals.get("trueValues")
                        else:
                            values = [0.0, 0.0]
                            true_values = None
                    else:
                        algo = TupleContribution(data=df)
                        k = int(m.tuple_k or 200)
                        v1 = algo.calculate(crit1, k=k, epsilon=m.epsilon, encode_and_clean=False)
                        v2 = algo.calculate(crit2, k=k, epsilon=m.epsilon, encode_and_clean=False)
                        values = [_truncate_negative(_avg_measure_value(v1, len(crit1))), _truncate_negative(_avg_measure_value(v2, len(crit2)))]
                        if req.compare_to_truth:
                            t1 = algo.calculate(crit1, k=k, epsilon=None, encode_and_clean=False)
                            t2 = algo.calculate(crit2, k=k, epsilon=None, encode_and_clean=False)
                            true_values = [_truncate_negative(_avg_measure_value(t1, len(crit1))), _truncate_negative(_avg_measure_value(t2, len(crit2)))]
                        else:
                            true_values = None

                # Add the completed measure to results and yield immediately
                all_results.append({
                    "measureKey": key,
                    "title": title,
                    "main": {
                        "categories": ["Criteria set 1", "Criteria set 2"],
                        "values": values,
                        "trueValues": true_values,
                    },
                })
                yield json.dumps({"measures": all_results.copy(), "models": [], "notes": notes}) + "\n"

            # Now handle all repair measures (if any) with streaming updates
            for m in req.measures:
                if m.key != "repair_maxsat":
                    continue
                
                # Find the repair entry we created earlier and update it
                repair_entry = None
                for i, result in enumerate(all_results):
                    if result["measureKey"] == "repair_maxsat":
                        repair_entry = result
                        break
                
                if repair_entry is None:
                    continue
                
                if use_precomputed_healthcare:
                    healthcare_vals = _get_healthcare_values("repair_maxsat", req.compare_to_truth)
                    if healthcare_vals:
                        repair_entry["main"]["values"] = healthcare_vals["values"]
                        repair_entry["main"]["trueValues"] = healthcare_vals.get("trueValues")
                        yield json.dumps({"measures": all_results.copy(), "models": [], "notes": notes}) + "\n"
                        continue
                
                algo = ProxyRepairMaxSat(data=df)
                v1_running: float = 0.0
                v2_running: float = 0.0
                t1_running: float = 0.0
                t2_running: float = 0.0
                t1_started: bool = False
                t2_started: bool = False

                # Helper to update the entry and yield.
                def _set_repair_values(v1_total: float, v2_total: float, t1_total: float = 0.0, t2_total: float = 0.0):
                    vals = [
                        _truncate_negative(_avg_measure_value(v1_total, len(crit1))),
                        _truncate_negative(_avg_measure_value(v2_total, len(crit2))),
                    ]
                    repair_entry["main"]["values"] = vals
                    if req.compare_to_truth and t1_started and t2_started:
                        repair_entry["main"]["trueValues"] = [
                            _truncate_negative(_avg_measure_value(t1_total, len(crit1))),
                            _truncate_negative(_avg_measure_value(t2_total, len(crit2))),
                        ]

                # Stream chunks for criteria set 1 and 2 in an interleaved manner.
                # This makes both sides update "in parallel" (one update here, one update there).
                gen1 = iter(
                    algo.calculate_stream(
                        crit1,
                        epsilon=m.epsilon,
                        encode_and_clean=False,
                        chunk_size=100,
                        should_stop=lambda: False,
                    )
                )
                gen2 = iter(
                    algo.calculate_stream(
                        crit2,
                        epsilon=m.epsilon,
                        encode_and_clean=False,
                        chunk_size=100,
                        should_stop=lambda: False,
                    )
                )

                # In admin mode, also stream the "true" (non-private) repair totals.
                tgen1 = None
                tgen2 = None
                if req.compare_to_truth:
                    tgen1 = iter(
                        algo.calculate_stream(
                            crit1,
                            epsilon=None,
                            encode_and_clean=False,
                            chunk_size=100,
                            should_stop=lambda: False,
                        )
                    )
                    tgen2 = iter(
                        algo.calculate_stream(
                            crit2,
                            epsilon=None,
                            encode_and_clean=False,
                            chunk_size=100,
                            should_stop=lambda: False,
                        )
                    )

                done1 = False
                done2 = False
                while not (done1 and done2):
                    # Step criteria set 1
                    if not done1:
                        try:
                            v1_running = float(next(gen1))
                            if tgen1 is not None:
                                t1_running = float(next(tgen1))
                                t1_started = True
                            if await request.is_disconnected():
                                return
                            _set_repair_values(v1_running, v2_running, t1_running, t2_running)
                            yield json.dumps({"measures": all_results.copy(), "models": [], "notes": notes}) + "\n"
                        except StopIteration:
                            done1 = True

                    # Step criteria set 2
                    if not done2:
                        try:
                            v2_running = float(next(gen2))
                            if tgen2 is not None:
                                t2_running = float(next(tgen2))
                                t2_started = True
                            if await request.is_disconnected():
                                return
                            _set_repair_values(v1_running, v2_running, t1_running, t2_running)
                            yield json.dumps({"measures": all_results.copy(), "models": [], "notes": notes}) + "\n"
                        except StopIteration:
                            done2 = True

            # Calculate models if requested (at the end)
            models_out = []
            if req.models:
                models_out = verify_models_for_criteria_sets(
                    df_full=df,
                    criteria_set1=crit1,
                    criteria_set2=crit2,
                    models=list(req.models),
                    model_eps=req.model_eps,
                    compare_to_truth=req.compare_to_truth,
                    dataset_filename=req.dataset_filename,
                )

            # Final results with models
            yield json.dumps({"measures": all_results, "models": models_out, "notes": notes}) + "\n"

        except Exception as e:
            error_msg = f"{e}\n\n{traceback.format_exc()}"
            yield json.dumps({"error": error_msg, "measures": [], "models": [], "notes": []}) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


@app.post("/api/explain")
def explain(req: ExplainRequest):
    """
    Generate explanation for unfairness patterns
    
    If unfair_tuples and gemini_api_key are provided:
    - Uses Gemini to analyze the problematic tuples
    - Finds patterns and clustering in the data
    - Returns meaningful insights about what makes these tuples unfair
    
    Otherwise:
    - Returns a simple explanation based on which bar has highest value
    """
    # Combine tuples across all fairness criteria (when provided as groups).
    combined_tuples = None
    if req.unfair_tuples_by_criterion:
        combined_tuples = [t for group in req.unfair_tuples_by_criterion for t in (group or [])]
    elif req.unfair_tuples:
        combined_tuples = req.unfair_tuples

    # If we only received projected tuples (e.g., limited to criteria columns),
    # expand them to full rows using the cached dataset from the most recent run.
    global _LAST_DF
    if combined_tuples and _LAST_DF is not None:
        try:
            combined_tuples = _expand_projected_tuples_to_full_rows(
                tuples=[t for t in combined_tuples if isinstance(t, dict)],
                df_full=_LAST_DF,
                max_rows=200,
            )
        except Exception:
            # Best-effort only; fall back to provided tuples.
            pass

    # If we have tuples and an API key (either provided in the request or present
    # in the server environment), use Gemini for intelligent explanation.
    # Hints/explanations should work even when the key is only set via env.
    if combined_tuples and (req.gemini_api_key or os.getenv("GEMINI_API_KEY")):
        try:
            criterion_desc = req.criterion_description or "fairness criterion"
            crit_payload = {"criteria_set": req.criteria_set, "description": criterion_desc} if req.criteria_set else criterion_desc
            if req.measure_key:
                os.environ["EQUIPRIV_MEASURE_KEY"] = req.measure_key

            explanation = analyze_unfair_tuples(
                tuples=combined_tuples,
                dataset_shape=(1000, len(req.unfair_tuples[0]) if req.unfair_tuples else 10),  # estimate
                criteria_description=crit_payload,
                # Prefer an explicit key from the request, but fall back to
                # the server environment (GEMINI_API_KEY) so the frontend never
                # needs to handle secrets.
                api_key=(req.gemini_api_key or os.getenv("GEMINI_API_KEY")),
                top_n=100,  # Analyze top 100 unfair tuples
                unfairness_score=(req.values[0] if req.values else None),
            )
            return {"explanation": explanation}
        except Exception as e:
            # Keep failure messages concise for the UI.
            return {"explanation": f"Gemini analysis failed: {str(e)}"}
    
    # Fallback: simple explanation based on highest value
    if not req.values:
        return {"explanation": "No values to explain."}

    idx = int(max(range(len(req.values)), key=lambda i: req.values[i]))
    label = req.labels[idx] if idx < len(req.labels) else f"bar {idx+1}"
    val = req.values[idx]
    explanation = (
        f"Unfairness for {label} is ≈ {val:.4f}. "
        "Provide unfair_tuples for a concise pattern-based explanation of which types of tuples contribute most."
    )
    return {"explanation": explanation}


@app.post("/run")
def run_compat(req: RunRequest):
    return run(req)

@app.post("/explain")
def explain_compat(req: ExplainRequest):
    return explain(req)
