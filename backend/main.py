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
import asyncio
import threading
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
from .gemini_integration import analyze_unfair_tuples, explain_from_dp_release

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
    epsilon: float = Field(..., ge=0.0)     # Privacy budget for differential privacy (per iteration)
    tuple_k: Optional[int] = None           # For tuple contribution: top-k tuples to consider
    # Number of DP repetitions to average over. The histogram's error bar does not come from
    # these -- a measure's noise std is known exactly from its sensitivity -- but the measured
    # point on the privacy-accuracy trade-off curve does, and averages over this many releases. Defaults to 5.
    iterations: int = Field(5, ge=1)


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
    # Optional per-model iteration counts. Each model's DP verification is repeated this many
    # times and averaged; the standard deviation across runs is reported. Defaults to 5.
    model_iterations: Optional[dict[str, int]] = None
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

    # --- Differentially private release context -------------------------------------------
    # Sent in every mode, and the *only* thing sent when admin mode is off. Each field is
    # already on screen, so forwarding it to the LLM discloses nothing beyond running the
    # measure -- unlike unfair_tuples above, which are exact records.
    # Every bar of the chart as {"label": str, "value": float, "std": float | None}.
    all_bars: Optional[list[dict]] = None
    epsilon: Optional[float] = None          # budget this measure was computed at
    row_count: Optional[int] = None
    column_count: Optional[int] = None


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


def _accumulate_error(acc: dict, values: list) -> None:
    """Fold one release's distance from the non-private value into the accumulator.

    No-op until the ground truth is known (it is computed on the first iteration), and so a
    no-op entirely when compare_to_truth is off -- there is nothing to measure error against.
    """
    if acc.get("true") is None:
        return
    for k in (0, 1):
        e = abs(float(values[k]) - float(acc["true"][k]))
        acc["errsum"][k] += e
        acc["errn"][k] += 1
        acc["errmin"][k] = e if acc["errmin"][k] is None else min(acc["errmin"][k], e)
        acc["errmax"][k] = e if acc["errmax"][k] is None else max(acc["errmax"][k], e)


def _measured_error(acc: dict) -> Optional[dict]:
    """Mean |release - truth| over the repetitions, per criteria set, with the observed range.

    This is the empirical counterpart of the analytic noise scale, and it is deliberately the
    mean of the *errors* of individual releases rather than the error of their mean -- the
    distinction the paper's experiment relies on. Averaging the releases first would shrink the
    deviation by roughly sqrt(repetitions), putting the point systematically below the
    E|Laplace(b)| = b curve it is meant to be compared against.

    Returns None until at least one release has been compared against the truth.
    """
    if acc["errn"][0] <= 0 or acc["errn"][1] <= 0:
        return None
    return {
        "mean": [acc["errsum"][k] / acc["errn"][k] for k in (0, 1)],
        "min": [float(acc["errmin"][k]) for k in (0, 1)],
        "max": [float(acc["errmax"][k]) for k in (0, 1)],
        "runs": int(min(acc["errn"][0], acc["errn"][1])),
    }


def _laplace_std(sensitivity, epsilon, n_criteria: int):
    """Exact std of the DP noise on one reported measure value, or None if there is none.

    Every measure adds a single Laplace(sensitivity / eps) draw to its total over the criteria
    set, and the reported value divides that total by |criteria|; the noise on it is therefore
    Laplace(sensitivity / (eps * |criteria|)), whose std is sqrt(2) times that scale.

    This is exact at any number of repetitions, including the first, where a sample std across
    runs does not exist at all -- and it stays exact where that sample std, built from a handful
    of draws, carries ~35% error at five repetitions and is biased low.

    Each measure's sensitivity happens to be proportional to |criteria|, so the |criteria| terms
    cancel and the result does not depend on the size of the criteria set. It is still computed
    from the sensitivity the measure reports rather than hard-coded here, so it follows any
    change to a measure's sensitivity analysis.
    """
    if sensitivity is None or epsilon is None or n_criteria <= 0:
        return None
    eps = float(epsilon)
    if eps <= 0:
        return None
    return float((2.0 ** 0.5) * float(sensitivity) / (eps * n_criteria))


def _noisy_draw(algo, criteria: list, epsilon, **kwargs) -> tuple:
    """One DP draw of `algo` over `criteria`, as (reported value, exact std of its noise).

    The sensitivity has to be read straight after the call: every measure resets
    `last_sensitivity` at the top of calculate(), so the later non-private call that produces
    ground-truth values would clear it.
    """
    total = algo.calculate(criteria, epsilon=epsilon, encode_and_clean=False, **kwargs)
    value = _avg_measure_value(total, len(criteria))
    std = _laplace_std(getattr(algo, "last_sensitivity", None), epsilon, len(criteria))
    return float(value), std


def _compute_measure_once(
    key: str,
    m: "MeasureRequest",
    df: pd.DataFrame,
    crit1: list,
    crit2: list,
    want_true: bool,
) -> tuple:
    """Compute one DP draw of a measure for both criteria sets.

    Returns (values, true_values, std_values) where each is [set1, set2] (true_values is None
    unless want_true). Values are per-criterion averaged, raw (see below). std_values is the
    exact std of the DP noise on each value, which the caller reports as the error bar.

    The two criteria sets can carry different noise: tuple contribution's sensitivity depends on
    whether the set conditions on an admissible attribute, so each set's std is read from the
    draw that produced it rather than assumed shared.
    """
    if key == "mutual_information_baseline":
        algo = MutualInformation(data=df)
        v1, s1 = _noisy_draw(algo, crit1, float(m.epsilon))
        v2, s2 = _noisy_draw(algo, crit2, float(m.epsilon))
    elif key == "mi_proxy_tvd":
        algo = ProxyMutualInformationTVD(data=df)
        v1, s1 = _noisy_draw(algo, crit1, m.epsilon)
        v2, s2 = _noisy_draw(algo, crit2, m.epsilon)
    elif key == "tuple_contribution":
        algo = TupleContribution(data=df)
        k = int(m.tuple_k or 200)
        v1, s1 = _noisy_draw(algo, crit1, m.epsilon, k=k)
        v2, s2 = _noisy_draw(algo, crit2, m.epsilon, k=k)
    else:  # repair_maxsat
        algo = ProxyRepairMaxSat(data=df)
        v1, s1 = _noisy_draw(algo, crit1, m.epsilon)
        v2, s2 = _noisy_draw(algo, crit2, m.epsilon)

    # Returned raw: the DP mechanism can push a single draw below zero, and truncating here would
    # bias the mean of the repetitions upwards and narrow the std. Truncation is applied once, to
    # the averaged value that is actually reported (see the callers).
    values = [float(v1), float(v2)]
    std_values = [s1, s2]

    true_values = None
    if want_true:
        if key == "mutual_information_baseline":
            t1 = _avg_measure_value(algo.calculate(crit1, epsilon=None, encode_and_clean=False), len(crit1))
            t2 = _avg_measure_value(algo.calculate(crit2, epsilon=None, encode_and_clean=False), len(crit2))
        elif key == "tuple_contribution":
            k = int(m.tuple_k or 200)
            t1 = _avg_measure_value(algo.calculate(crit1, k=k, epsilon=None, encode_and_clean=False), len(crit1))
            t2 = _avg_measure_value(algo.calculate(crit2, k=k, epsilon=None, encode_and_clean=False), len(crit2))
        else:  # mi_proxy_tvd, repair_maxsat
            t1 = _avg_measure_value(algo.calculate(crit1, epsilon=None, encode_and_clean=False), len(crit1))
            t2 = _avg_measure_value(algo.calculate(crit2, epsilon=None, encode_and_clean=False), len(crit2))
        true_values = [_truncate_negative(float(t1)), _truncate_negative(float(t2))]

    return values, true_values, std_values


def _truncate_negative(value: float) -> float:
    """Truncate negative values to 0.

    Applied only to the value that is finally reported, never to the individual DP draws that are
    averaged: clipping each draw would make the mean of the repetitions optimistic and shrink the
    reported std for measures whose true value sits close to zero.
    """
    return max(0.0, value)


def _std_values(acc: dict, n: int) -> list[float]:
    """Sample standard deviation across the DP repetitions, per criteria set.

    This is the spread of a *single* epsilon-DP release, not of the mean that is plotted: the
    repetitions are a Monte-Carlo characterisation of the mechanism, so the error bar should
    describe how far one release lands from the truth and stay put as repetitions are added. A
    confidence interval of the mean would instead shrink like 1/sqrt(n) and read, misleadingly,
    as the measure being less perturbed by DP the longer the demo is left running.

    Used for the models only. Their noise enters during training -- diffprivlib for the random
    forest, DP-SGD for the network -- so the spread of the resulting disparity has no closed
    form and has to be measured. The measures all perturb a deterministic value with one Laplace
    draw, so they use the exact std from `_laplace_std` instead and need no repetitions for it.

    Needs n >= 2 (one release carries no empirical spread).

    `acc` is a running accumulator holding "sum" and "sumsq" of the raw (untruncated) per-run
    values for [criteria set 1, criteria set 2].
    """
    out: list[float] = []
    for k in (0, 1):
        var_k = max(0.0, (acc["sumsq"][k] - acc["sum"][k] * acc["sum"][k] / n) / (n - 1))
        out.append(float(var_k ** 0.5))
    return out


def _laplace_noisy_nonnegative(value: float, epsilon: float) -> float:
    """Add Laplace noise and truncate to be non-negative.

    Note: This is used for a lightweight baseline visualization (epsilon fixed to 10).
    """
    if epsilon is None or epsilon <= 0:
        return _truncate_negative(value)
    noisy = float(value) + float(np.random.laplace(loc=0.0, scale=1.0 / float(epsilon)))
    return _truncate_negative(noisy)


def _prepare_aggregate_query(df: pd.DataFrame, spec: "AggQuerySpec") -> tuple:
    """Prepare one aggregate query for a fairness criterion "a independent of b, given c".

      - a (first attribute):  the protected attribute; results are grouped BY this
      - b (second attribute): the score column being aggregated (e.g. decile_score)
      - c: the admissible/given attribute conditioned on (inner grouping); optional

    Results are reported per protected group. With an admissible attribute c, the value for a
    protected group is the aggregate over c of the per-(protected, c) aggregates.

    Computes the exact (non-private) per-group value and the per-group Laplace scale used to
    draw DP noise. Noise scale = sensitivity / ε, with sensitivity from the observed range of the
    aggregated column (range = max - min):
      - average: sensitivity = range / group_size
      - median:  sensitivity = range + 1

    Returns (group_label, value_label, groups) where each group is
    {"group": str, "trueValue": float, "scale": float}.
    """
    prot_col = (spec.criterion.a or "").strip()    # protected -> results grouped BY this
    agg_col = (spec.criterion.b or "").strip()      # second attribute -> aggregated score
    c = (spec.criterion.c or "").strip()            # admissible/given -> inner conditioning
    agg = spec.agg
    eps = float(spec.epsilon)

    if not prot_col or not agg_col:
        raise HTTPException(status_code=400, detail="Each query needs at least two criterion attributes.")
    for col in [prot_col, agg_col] + ([c] if c else []):
        if col not in df.columns:
            raise HTTPException(status_code=400, detail=f"Column '{col}' not found in dataset.")

    value_label = f"{'avg' if agg == 'average' else 'med'}_{agg_col}"
    group_label = prot_col

    # Keep only rows where the aggregated column is numeric.
    a_num = pd.to_numeric(df[agg_col], errors="coerce")
    mask = a_num.notna()
    cols = [prot_col] + ([c] if c else [])
    sub = df.loc[mask, cols].copy()
    sub["_a"] = a_num[mask].astype(float)

    if sub.empty:
        return group_label, value_label, []

    rng = float(sub["_a"].max() - sub["_a"].min())
    if rng < 0:
        rng = 0.0

    def _agg(series: pd.Series) -> float:
        return float(series.mean() if agg == "average" else series.median())

    def _scale(group_size: int) -> float:
        sens = (rng / group_size) if (agg == "average" and group_size > 0) else (rng + 1.0)
        return sens / eps

    groups: list[dict] = []
    if c:
        # Inner: aggregate the score over each (protected, c) group. Outer: aggregate those
        # per protected group.
        inner = sub.groupby([prot_col, c])["_a"].apply(_agg).reset_index()
        for pval, grp in inner.groupby(prot_col):
            groups.append({
                "group": str(pval),
                "trueValue": _agg(grp["_a"]),
                "scale": _scale(int((sub[prot_col] == pval).sum())),
            })
    else:
        # Flat group-by: one aggregate of the score per protected group.
        for pval, series in sub.groupby(prot_col)["_a"]:
            groups.append({
                "group": str(pval),
                "trueValue": _agg(series),
                "scale": _scale(int(len(series))),
            })

    groups.sort(key=lambda g: g["group"])
    return group_label, value_label, groups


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
    # The whole computation is synchronous and CPU-bound (pandas, z3, torch). Run it as a plain
    # generator in a background thread (see generate() below) so it never blocks the event loop,
    # letting other endpoints — e.g. /api/query — be served concurrently while this streams.
    def _produce(stop_event: threading.Event):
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

            # Build measure entries in request order. Each measure is repeated `iterations`
            # times and the noisy values are averaged, streamed after each iteration (like
            # repair). The error bar is the exact std of a single DP release, taken from the
            # measure's sensitivity rather than estimated across runs, so it is reported from
            # the first iteration on.
            all_results = []
            m_acc = []  # per-measure accumulators: running sum/sumsq for [set1, set2] + true values
            _titles = {
                "mutual_information_baseline": "Mutual Information (baseline)",
                "mi_proxy_tvd": "TVD-based Unfairness",
                "repair_maxsat": "Repair-based Unfairness",
                "tuple_contribution": "Contribution-based Unfairness",
            }
            for m in req.measures:
                all_results.append({
                    "measureKey": m.key,
                    "title": _titles.get(m.key, m.key),
                    # The budget this result was actually computed at. Reported so the UI can
                    # anchor the privacy-accuracy trade-off curve to the run rather than to the epsilon
                    # input, which the user may edit after running without recomputing.
                    "epsilon": float(m.epsilon),
                    "main": {
                        "categories": ["Criteria set 1", "Criteria set 2"],
                        "values": [0.0, 0.0],
                        "trueValues": None,
                        "stdValues": None,
                        "measuredError": None,
                    },
                })
                m_acc.append({
                    "sum": [0.0, 0.0], "sumsq": [0.0, 0.0], "n": 0, "true": None,
                    # Running |release - truth| across repetitions, for the measured point on
                    # the privacy-accuracy trade-off curve. Stays empty unless compare_to_truth is set.
                    "errsum": [0.0, 0.0], "errn": [0, 0],
                    "errmin": [None, None], "errmax": [None, None],
                })

            if req.measures:
                # Initial yield so the UI shows placeholder entries immediately.
                yield json.dumps({"measures": all_results.copy(), "models": [], "notes": notes}) + "\n"

                m_iters = [max(1, int(m.iterations or 5)) for m in req.measures]

                # A step-generator per measure. Advancing it by one step does a unit of work and
                # mutates the measure's entry in all_results: a full iteration for non-repair
                # measures, or a single chunk for repair. Round-robin over them (below) so repair
                # is computed in parallel with the other measures -- one chunk of the first
                # criteria set, then one chunk of the second, and so on.

                def _nonrepair_gen(idx):
                    m = req.measures[idx]
                    a = m_acc[idx]
                    entry = all_results[idx]
                    for it in range(m_iters[idx]):
                        want_true = req.compare_to_truth and (a["true"] is None)
                        values, true_values, std_values = _compute_measure_once(m.key, m, df, crit1, crit2, want_true)
                        for kk in (0, 1):
                            a["sum"][kk] += values[kk]
                            a["sumsq"][kk] += values[kk] ** 2
                        a["n"] += 1
                        if want_true and true_values is not None:
                            a["true"] = true_values
                        _accumulate_error(a, values)
                        n = a["n"]
                        # Raw (possibly negative) draws are averaged; only the reported mean is
                        # truncated at zero.
                        entry["main"]["values"] = [_truncate_negative(a["sum"][kk] / n) for kk in (0, 1)]
                        entry["main"]["trueValues"] = a["true"]
                        # The std is known exactly from the measure's own sensitivity analysis,
                        # so the error bar is right from the first iteration and does not drift
                        # as further repetitions come in.
                        entry["main"]["stdValues"] = std_values
                        entry["main"]["measuredError"] = _measured_error(a)
                        yield

                def _repair_gen(idx):
                    m = req.measures[idx]
                    a = m_acc[idx]
                    entry = all_results[idx]
                    algo = ProxyRepairMaxSat(data=df)

                    # The repair measure adds a single Laplace(2*|criteria|/eps) draw to the
                    # total repair size, so the std of the reported value is known before any
                    # work happens: set it once, and the error bar is present throughout the
                    # chunk-by-chunk animation rather than appearing at the end of a run.
                    # calculate_stream() does not record a sensitivity (two interleaved streams
                    # share this instance), so pass the value from its own analysis.
                    entry["main"]["stdValues"] = [
                        _laplace_std(2 * len(crit1), m.epsilon, len(crit1)),
                        _laplace_std(2 * len(crit2), m.epsilon, len(crit2)),
                    ]

                    # Provisional display while a run is in progress.
                    #
                    # Until the first run completes there is nothing final to show, so the bar
                    # animates from the in-progress chunk totals. Once at least one run has
                    # finished we show the mean over *completed* runs only: folding a partial
                    # total into the average would drag the displayed value far below the real
                    # one for most of every subsequent iteration.
                    # Either way the truncation happens here, on the value being displayed, not on
                    # the per-run values folded into the accumulator.
                    def _disp(v1_run, v2_run):
                        if a["n"] > 0:
                            return [_truncate_negative(a["sum"][k] / a["n"]) for k in (0, 1)]
                        pv1 = _truncate_negative(_avg_measure_value(v1_run, len(crit1)))
                        pv2 = _truncate_negative(_avg_measure_value(v2_run, len(crit2)))
                        return [pv1, pv2]

                    # Running (non-private) value while the true totals stream chunk-by-chunk,
                    # so the true bar animates alongside the noisy bar during computation.
                    def _disp_true(t1_run, t2_run):
                        return [
                            _truncate_negative(_avg_measure_value(t1_run, len(crit1))),
                            _truncate_negative(_avg_measure_value(t2_run, len(crit2))),
                        ]

                    for it in range(m_iters[idx]):
                        want_true = req.compare_to_truth and (a["true"] is None)
                        gen1 = iter(algo.calculate_stream(crit1, epsilon=m.epsilon, encode_and_clean=False, chunk_size=100, should_stop=lambda: False))
                        gen2 = iter(algo.calculate_stream(crit2, epsilon=m.epsilon, encode_and_clean=False, chunk_size=100, should_stop=lambda: False))
                        tgen1 = tgen2 = None
                        if want_true:
                            tgen1 = iter(algo.calculate_stream(crit1, epsilon=None, encode_and_clean=False, chunk_size=100, should_stop=lambda: False))
                            tgen2 = iter(algo.calculate_stream(crit2, epsilon=None, encode_and_clean=False, chunk_size=100, should_stop=lambda: False))
                        v1_run = v2_run = 0.0
                        t1_run = t2_run = 0.0
                        t1_started = t2_started = False
                        done1 = done2 = False
                        while not (done1 and done2):
                            if not done1:
                                try:
                                    v1_run = float(next(gen1))
                                    if tgen1 is not None:
                                        t1_run = float(next(tgen1))
                                        t1_started = True
                                    entry["main"]["values"] = _disp(v1_run, v2_run)
                                    entry["main"]["trueValues"] = _disp_true(t1_run, t2_run) if want_true else a["true"]
                                    yield  # one chunk of criteria set 1
                                except StopIteration:
                                    done1 = True
                            if not done2:
                                try:
                                    v2_run = float(next(gen2))
                                    if tgen2 is not None:
                                        t2_run = float(next(tgen2))
                                        t2_started = True
                                    entry["main"]["values"] = _disp(v1_run, v2_run)
                                    entry["main"]["trueValues"] = _disp_true(t1_run, t2_run) if want_true else a["true"]
                                    yield  # one chunk of criteria set 2
                                except StopIteration:
                                    done2 = True

                        # Fold this iteration's finals into the running mean, untruncated -- the DP
                        # noise may have pushed them below zero, and clipping before averaging
                        # would bias the mean up and shrink the std.
                        fv1 = _avg_measure_value(v1_run, len(crit1))
                        fv2 = _avg_measure_value(v2_run, len(crit2))
                        a["sum"][0] += fv1
                        a["sum"][1] += fv2
                        a["sumsq"][0] += fv1 ** 2
                        a["sumsq"][1] += fv2 ** 2
                        a["n"] += 1
                        if want_true and t1_started and t2_started:
                            a["true"] = [
                                _truncate_negative(_avg_measure_value(t1_run, len(crit1))),
                                _truncate_negative(_avg_measure_value(t2_run, len(crit2))),
                            ]
                        _accumulate_error(a, [fv1, fv2])
                        n = a["n"]
                        entry["main"]["values"] = [_truncate_negative(a["sum"][k] / n) for k in (0, 1)]
                        entry["main"]["trueValues"] = a["true"]
                        entry["main"]["measuredError"] = _measured_error(a)
                        yield

                step_gens = [
                    _repair_gen(idx) if m.key == "repair_maxsat" else _nonrepair_gen(idx)
                    for idx, m in enumerate(req.measures)
                ]

                # Round-robin: advance every measure one step per round so they progress together,
                # with repair interleaved chunk-by-chunk with the other measures.
                active = list(range(len(step_gens)))
                while active:
                    still = []
                    for gi in active:
                        try:
                            next(step_gens[gi])
                        except StopIteration:
                            continue
                        still.append(gi)
                        yield json.dumps({"measures": all_results.copy(), "models": [], "notes": notes}) + "\n"
                        if stop_event.is_set():
                            return
                    active = still

            # Calculate models if requested (at the end). Each model's DP verification is
            # repeated `iterations` times; noisy values are averaged and streamed after each
            # iteration (like repair), and the standard deviation across runs is reported from
            # the second iteration on.
            if req.models:
                model_titles = {"random_forest": "Random Forest", "neural_network": "Neural Network"}
                m_iters = {m: max(1, int((req.model_iterations or {}).get(m, 5) or 5)) for m in req.models}
                max_m_iter = max(m_iters.values())
                # Per model: running sum/sumsq of noisy values for [set1, set2], plus true values.
                m_acc = {m: {"sum": [0.0, 0.0], "sumsq": [0.0, 0.0], "n": 0, "true": None} for m in req.models}

                def build_models_out() -> list:
                    out = []
                    for m in req.models:
                        a = m_acc[m]
                        n = a["n"]
                        # Raw per-run values are averaged; only the reported mean is truncated.
                        values = [_truncate_negative(a["sum"][k] / n) if n > 0 else 0.0 for k in (0, 1)]
                        # As for the measures, report the std from the second completed
                        # iteration onwards so it survives an early stop.
                        std_values = _std_values(a, n) if n > 1 else None
                        out.append({
                            "modelKey": m,
                            "title": model_titles.get(m, m),
                            "data": {
                                "categories": ["Criteria set 1", "Criteria set 2"],
                                "values": values,
                                "trueValues": a["true"],
                                "stdValues": std_values,
                            },
                        })
                    return out

                for it in range(max_m_iter):
                    for m in req.models:
                        if stop_event.is_set():
                            return
                        if it >= m_iters[m]:
                            continue
                        # Compute the (deterministic) true values only once, on the first iteration.
                        want_true = req.compare_to_truth and (m_acc[m]["true"] is None)
                        block = verify_models_for_criteria_sets(
                            df_full=df,
                            criteria_set1=crit1,
                            criteria_set2=crit2,
                            models=[m],
                            model_eps=req.model_eps,
                            compare_to_truth=want_true,
                            dataset_filename=req.dataset_filename,
                        )[0]
                        vals = block["data"]["values"]
                        a = m_acc[m]
                        for k in (0, 1):
                            a["sum"][k] += float(vals[k])
                            a["sumsq"][k] += float(vals[k]) ** 2
                        a["n"] += 1
                        if want_true:
                            a["true"] = block["data"]["trueValues"]
                    yield json.dumps({
                        "measures": all_results,
                        "models": build_models_out(),
                        "notes": notes,
                    }) + "\n"
            elif not req.measures:
                # Nothing was streamed above (no measures, no models): emit one final message.
                yield json.dumps({"measures": all_results, "models": [], "notes": notes}) + "\n"

        except Exception as e:
            error_msg = f"{e}\n\n{traceback.format_exc()}"
            yield json.dumps({"error": error_msg, "measures": [], "models": [], "notes": []}) + "\n"

    async def generate():
        # Drive _produce() on a worker thread and relay its messages through an async queue.
        # The event loop only shuffles queue items, so it stays free to serve other requests
        # (e.g. /api/query) concurrently while the heavy computation runs in the thread.
        stop_event = threading.Event()
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        done = object()

        def _pump():
            try:
                for msg in _produce(stop_event):
                    loop.call_soon_threadsafe(q.put_nowait, msg)
                    if stop_event.is_set():
                        break
            finally:
                loop.call_soon_threadsafe(q.put_nowait, done)

        pump_task = asyncio.create_task(asyncio.to_thread(_pump))
        disconnected = False
        try:
            while True:
                msg = await q.get()
                if msg is done:
                    break
                if not disconnected:
                    yield msg
                    if await request.is_disconnected():
                        disconnected = True
                        stop_event.set()  # ask the worker to stop; keep draining until `done`
        finally:
            stop_event.set()
            try:
                await pump_task
            except Exception:
                pass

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

    api_key = req.gemini_api_key or os.getenv("GEMINI_API_KEY")

    # The DP release context. In private mode it is the entire prompt; in admin mode it rides
    # along with the tuples so the answer covers both the released scores and the record
    # patterns, instead of the patterns replacing the scores.
    release = {
        "measure_title": req.title,
        "clicked_label": (req.labels[0] if req.labels else "this criteria set"),
        "bars": req.all_bars,
        "criteria_set": req.criteria_set,
        "criterion_description": req.criterion_description,
        "epsilon": req.epsilon,
        "row_count": req.row_count,
        "column_count": req.column_count,
    } if req.all_bars else None

    # If we have tuples and an API key (either provided in the request or present
    # in the server environment), use Gemini for intelligent explanation.
    # Hints/explanations should work even when the key is only set via env.
    if combined_tuples and api_key:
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
                api_key=api_key,
                top_n=100,  # Analyze top 100 unfair tuples
                unfairness_score=(req.values[0] if req.values else None),
                release=release,
            )
            return {"explanation": explanation}
        except Exception as e:
            # Keep failure messages concise for the UI.
            return {"explanation": f"Gemini analysis failed: {str(e)}"}

    # No tuples: the caller is in private mode, where sending records would break the very
    # guarantee the demo is about. Explain from the DP release alone -- noisy scores, their
    # exact noise std, epsilon and the criteria -- so the histogram is still explainable with
    # nothing about any individual leaving the machine.
    if api_key and release:
        try:
            explanation = explain_from_dp_release(**release, api_key=api_key)
            return {"explanation": explanation}
        except Exception as e:
            return {"explanation": f"Gemini analysis failed: {str(e)}"}

    
    # Fallback: simple explanation based on highest value
    if not req.values:
        return {"explanation": "No values to explain."}

    idx = int(max(range(len(req.values)), key=lambda i: req.values[i]))
    label = req.labels[idx] if idx < len(req.labels) else f"bar {idx+1}"
    val = req.values[idx]
    # Name the actual reason. Without a key this is the only path a click can take, in either
    # mode, and blaming the tuples sends the reader looking in the wrong place.
    reason = (
        "A written explanation needs a Gemini API key: set GEMINI_API_KEY in backend/.env "
        "(or as an environment variable) and restart the backend."
        if not api_key else
        "No release context or example tuples were provided to explain it from."
    )
    return {"explanation": f"Unfairness for {label} is ≈ {val:.4f}. {reason}"}


@app.post("/api/query")
def run_queries(req: AggQueryRequest):
    """Run aggregate queries with differential privacy (a single noisy draw per group).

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

    results = []
    for spec in req.queries:
        group_label, value_label, groups = _prepare_aggregate_query(df, spec)
        rows = []
        for g in groups:
            noise = float(np.random.laplace(loc=0.0, scale=g["scale"])) if g["scale"] > 0 else 0.0
            rows.append({
                "group": g["group"],
                "value": float(g["trueValue"] + noise),
                "trueValue": g["trueValue"] if req.compare_to_truth else None,
            })
        results.append({"groupLabel": group_label, "valueLabel": value_label, "rows": rows})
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
