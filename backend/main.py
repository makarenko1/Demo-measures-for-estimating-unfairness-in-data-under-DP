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


class AggQuerySpec(BaseModel):
    """One aggregate query: the (first) criterion of a set, its aggregate function, and ε."""
    criterion: CriteriaTriple
    agg: Literal["average", "median"] = "average"
    epsilon: float = Field(..., gt=0.0)  # privacy budget (must be positive)


class AggQueryRequest(BaseModel):
    """Request to run aggregate queries with differential privacy."""
    csv_text: str
    dataset_filename: str = ""
    queries: list[AggQuerySpec]
    compare_to_truth: bool = False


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


def _laplace_std(sensitivity: Optional[float], epsilon: Optional[float], n_crit: int) -> Optional[float]:
    """Std of the DP Laplace noise on the displayed (per-criterion averaged) measure value.

    Each measure adds Laplace(scale = sensitivity / epsilon) to the total over the criteria,
    which is then divided by the number of criteria for display. Laplace(scale=b) has
    std = sqrt(2) * b, so the displayed std = sqrt(2) * sensitivity / (epsilon * n_crit).
    Returns None when no noise is applied (e.g. epsilon missing).
    """
    if sensitivity is None or epsilon is None or float(epsilon) <= 0 or n_crit <= 0:
        return None
    return float((2.0 ** 0.5) * float(sensitivity) / (float(epsilon) * n_crit))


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


def _run_aggregate_query(df: pd.DataFrame, spec: "AggQuerySpec", compare_to_truth: bool) -> dict:
    """Execute one aggregate query for a fairness criterion "a independent of b, given c".

      - a: the score column being aggregated (e.g. decile_score)
      - b: the protected attribute grouped inside the subquery (e.g. race)
      - c: the admissible/given attribute the outer query groups by (e.g. age_cat); optional

    Differential privacy is applied by adding Laplace(scale = sensitivity / ε) noise to each
    output group. Sensitivity is derived per query from the observed range of a (range = max - min):
      - average: sensitivity = range / group_size  (e.g. Adult income>50K ∈ {0,1} -> 1/n;
                 Compas decile_score ∈ [1,10] -> 9/n)
      - median:  sensitivity = range + 1           (e.g. Compas decile_score -> 10)
    where group_size is the number of contributing rows for that output group.
    Non-private (true) values are included only when compare_to_truth is set (admin mode).
    """
    a = (spec.criterion.a or "").strip()
    b = (spec.criterion.b or "").strip()
    c = (spec.criterion.c or "").strip()
    agg = spec.agg
    eps = float(spec.epsilon)

    if not a or not b:
        raise HTTPException(status_code=400, detail="Each query needs at least columns a and b.")
    for col in [a, b] + ([c] if c else []):
        if col not in df.columns:
            raise HTTPException(status_code=400, detail=f"Column '{col}' not found in dataset.")

    value_label = f"{'avg' if agg == 'average' else 'med'}_{a}"
    group_label = c or ""

    # Keep only rows where the aggregated column is numeric.
    a_num = pd.to_numeric(df[a], errors="coerce")
    mask = a_num.notna()
    cols = [b] + ([c] if c else [])
    sub = df.loc[mask, cols].copy()
    sub["_a"] = a_num[mask].astype(float)

    if sub.empty:
        return {"groupLabel": group_label, "valueLabel": value_label, "rows": []}

    rng = float(sub["_a"].max() - sub["_a"].min())
    if rng < 0:
        rng = 0.0

    def _agg(series: pd.Series) -> float:
        return float(series.mean() if agg == "average" else series.median())

    def _sensitivity(group_size: int) -> float:
        if agg == "average":
            return (rng / group_size) if group_size > 0 else 0.0
        return rng + 1.0  # median

    def _noisy(true_value: float, group_size: int) -> float:
        scale = _sensitivity(group_size) / eps
        noise = float(np.random.laplace(loc=0.0, scale=scale)) if scale > 0 else 0.0
        return true_value + noise

    rows: list[dict] = []
    if c:
        # Inner: aggregate a over each (b, c) group. Outer: aggregate those per c.
        inner = sub.groupby([b, c])["_a"].apply(_agg).reset_index()
        for cval, grp in inner.groupby(c):
            true_value = _agg(grp["_a"])
            group_size = int((sub[c] == cval).sum())
            rows.append({
                "group": str(cval),
                "value": _noisy(true_value, group_size),
                "trueValue": true_value if compare_to_truth else None,
            })
        rows.sort(key=lambda r: r["group"])
    else:
        inner = sub.groupby([b])["_a"].apply(_agg)
        true_value = _agg(inner)
        group_size = int(len(sub))
        rows.append({
            "group": "(all)",
            "value": _noisy(true_value, group_size),
            "trueValue": true_value if compare_to_truth else None,
        })

    return {"groupLabel": group_label, "valueLabel": value_label, "rows": rows}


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
                    # Repair adds Laplace noise with sensitivity = 2 * len(criteria) (drawn once),
                    # so the displayed std = sqrt(2) * 2 / epsilon for each set.
                    repair_std = [
                        _laplace_std(2 * len(crit1), m.epsilon, len(crit1)),
                        _laplace_std(2 * len(crit2), m.epsilon, len(crit2)),
                    ]
                    # For repair, insert an entry now with 0 values, then stream updates below
                    repair_entry = {
                        "measureKey": key,
                        "title": title,
                        "main": {
                            "categories": ["Criteria set 1", "Criteria set 2"],
                            "values": [0.0, 0.0],
                            "trueValues": None,
                            "stdValues": repair_std,
                        },
                    }
                    all_results.append(repair_entry)
                    
                    # Yield the entry with initial 0 values
                    yield json.dumps({"measures": all_results.copy(), "models": [], "notes": notes}) + "\n"
                    continue  # Will be handled in repair streaming section below

                # Handle non-repair measures (calculate and yield immediately)
                if key == "mutual_information_baseline":
                    algo = MutualInformation(data=df)
                    mi1_total = algo.calculate(crit1, epsilon=float(m.epsilon), encode_and_clean=False)
                    sens1 = getattr(algo, "last_sensitivity", None)
                    mi2_total = algo.calculate(crit2, epsilon=float(m.epsilon), encode_and_clean=False)
                    sens2 = getattr(algo, "last_sensitivity", None)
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
                    std_values = [_laplace_std(sens1, m.epsilon, len(crit1)), _laplace_std(sens2, m.epsilon, len(crit2))]

                elif key == "mi_proxy_tvd":
                    algo = ProxyMutualInformationTVD(data=df)
                    v1 = algo.calculate(crit1, epsilon=m.epsilon, encode_and_clean=False)
                    sens1 = getattr(algo, "last_sensitivity", None)
                    v2 = algo.calculate(crit2, epsilon=m.epsilon, encode_and_clean=False)
                    sens2 = getattr(algo, "last_sensitivity", None)
                    values = [_truncate_negative(_avg_measure_value(v1, len(crit1))), _truncate_negative(_avg_measure_value(v2, len(crit2)))]
                    if req.compare_to_truth:
                        t1 = algo.calculate(crit1, epsilon=None, encode_and_clean=False)
                        t2 = algo.calculate(crit2, epsilon=None, encode_and_clean=False)
                        true_values = [_truncate_negative(_avg_measure_value(t1, len(crit1))), _truncate_negative(_avg_measure_value(t2, len(crit2)))]
                    else:
                        true_values = None
                    std_values = [_laplace_std(sens1, m.epsilon, len(crit1)), _laplace_std(sens2, m.epsilon, len(crit2))]

                else:  # tuple_contribution
                    algo = TupleContribution(data=df)
                    k = int(m.tuple_k or 200)
                    v1 = algo.calculate(crit1, k=k, epsilon=m.epsilon, encode_and_clean=False)
                    sens1 = getattr(algo, "last_sensitivity", None)
                    v2 = algo.calculate(crit2, k=k, epsilon=m.epsilon, encode_and_clean=False)
                    sens2 = getattr(algo, "last_sensitivity", None)
                    values = [_truncate_negative(_avg_measure_value(v1, len(crit1))), _truncate_negative(_avg_measure_value(v2, len(crit2)))]
                    if req.compare_to_truth:
                        t1 = algo.calculate(crit1, k=k, epsilon=None, encode_and_clean=False)
                        t2 = algo.calculate(crit2, k=k, epsilon=None, encode_and_clean=False)
                        true_values = [_truncate_negative(_avg_measure_value(t1, len(crit1))), _truncate_negative(_avg_measure_value(t2, len(crit2)))]
                    else:
                        true_values = None
                    std_values = [_laplace_std(sens1, m.epsilon, len(crit1)), _laplace_std(sens2, m.epsilon, len(crit2))]

                # Add the completed measure to results and yield immediately
                all_results.append({
                    "measureKey": key,
                    "title": title,
                    "main": {
                        "categories": ["Criteria set 1", "Criteria set 2"],
                        "values": values,
                        "trueValues": true_values,
                        "stdValues": std_values,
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


@app.post("/api/query")
def run_queries(req: AggQueryRequest):
    """Run aggregate queries with differential privacy.

    Returns one result per query: {groupLabel, valueLabel, rows:[{group, value, trueValue}]}.
    `value` is the private (Laplace-noised) result; `trueValue` is the non-private result and is
    only populated when compare_to_truth (admin mode) is set.
    """
    try:
        df = pd.read_csv(io.StringIO(req.csv_text))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {e}")

    global _LAST_DF
    _LAST_DF = df.copy()

    results = [_run_aggregate_query(df, spec, req.compare_to_truth) for spec in req.queries]
    return {"results": results}


@app.post("/run")
def run_compat(req: RunRequest):
    return run(req)

@app.post("/explain")
def explain_compat(req: ExplainRequest):
    return explain(req)

@app.post("/query")
def run_queries_compat(req: AggQueryRequest):
    return run_queries(req)
