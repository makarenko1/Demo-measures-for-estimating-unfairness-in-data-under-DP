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

import io
import traceback
from typing import Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .measures.proxy_mutual_information_tvd import ProxyMutualInformationTVD
from .measures.proxy_repair_maxsat import ProxyRepairMaxSat
from .measures.tuple_contribution import TupleContribution
from .model_verification import verify_models_for_criteria_sets
from .openai_integration import analyze_unfair_tuples

# Type aliases for measure and model keys
MeasureKey = Literal["mi_proxy_tvd", "repair_maxsat", "tuple_contribution"]
ModelKey = Literal["random_forest", "neural_network"]


class CriteriaTriple(BaseModel):
    """
    Fairness criterion specification
    
    A fairness criterion defines the relationship between:
    - a: Protected attribute (e.g., "gender")
    - b: Response/outcome attribute (e.g., "hired")
    - c: Optional admissible set (attributes we can condition on, e.g., "education")
    
    Format representation: "a" depends on "b", given "c"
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
    criteria1: list[CriteriaTriple]
    criteria2: list[CriteriaTriple]
    measures: list[MeasureRequest]
    models: list[ModelKey] = []
    compare_to_truth: bool = False


class ExplainRequest(BaseModel):
    """
    Request for explanation of unfairness patterns
    
    Can include actual problematic tuples for ChatGPT analysis,
    or just summary statistics for a simpler explanation
    """
    title: str
    labels: list[str]
    values: list[float]
    truth_values: Optional[list[float]] = None
    # Optional: tuples that contribute to unfairness (for ChatGPT analysis)
    unfair_tuples: Optional[list[dict]] = None
    # Optional: OpenAI API key for ChatGPT-powered explanations
    openai_api_key: Optional[str] = None
    # Optional: human-readable description of the fairness criterion
    criterion_description: Optional[str] = None


app = FastAPI(title="DP Unfairness Demo Backend")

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


def _avg_measure_value(total: float, n: int) -> float:
    return float(total) / float(max(1, n))


def _truncate_negative(value: float) -> float:
    """Truncate negative values to 0."""
    return max(0.0, value)


@app.post("/api/run")
def run(req: RunRequest):
    """
    Contract:
      Returns JSON:
        {
          "measures": [{ "measureKey", "title", "main": {categories, values, trueValues?} }],
          "models":   [{ "modelKey", "title", "data": {categories, values, trueValues?} }],   # only if req.models not empty
          "notes":    [string]
        }
    """
    try:
        # Per your request: NO encode/clean here. Just load the CSV as-is.
        df = pd.read_csv(io.StringIO(req.csv_text))

        crit1 = _criteria_to_list(req.criteria1)
        crit2 = _criteria_to_list(req.criteria2)

        notes: list[str] = [
            f"Rows: {len(df)}",
            f"Columns: {len(df.columns)}",
        ]

        measures_out = []
        for m in req.measures:
            key = m.key
            title = (
                "Mutual Information Proxy (TVD)"
                if key == "mi_proxy_tvd"
                else "Repair MaxSAT Proxy"
                if key == "repair_maxsat"
                else "Tuple Contribution"
            )

            if key == "mi_proxy_tvd":
                algo = ProxyMutualInformationTVD(data=df)
                v1 = algo.calculate(crit1, epsilon=m.epsilon, encode_and_clean=False)
                v2 = algo.calculate(crit2, epsilon=m.epsilon, encode_and_clean=False)
                t1 = algo.calculate(crit1, epsilon=None, encode_and_clean=False) if req.compare_to_truth else None
                t2 = algo.calculate(crit2, epsilon=None, encode_and_clean=False) if req.compare_to_truth else None

            elif key == "repair_maxsat":
                algo = ProxyRepairMaxSat(data=df)
                v1 = algo.calculate(crit1, epsilon=m.epsilon, encode_and_clean=False, chunk_size=100)
                v2 = algo.calculate(crit2, epsilon=m.epsilon, encode_and_clean=False, chunk_size=100)
                t1 = algo.calculate(crit1, epsilon=None, encode_and_clean=False, chunk_size=100) if req.compare_to_truth else None
                t2 = algo.calculate(crit2, epsilon=None, encode_and_clean=False, chunk_size=100) if req.compare_to_truth else None

            else:  # tuple_contribution
                algo = TupleContribution(data=df)
                k = int(m.tuple_k or 200)
                v1 = algo.calculate(crit1, k=k, epsilon=m.epsilon, encode_and_clean=False)
                v2 = algo.calculate(crit2, k=k, epsilon=m.epsilon, encode_and_clean=False)
                t1 = algo.calculate(crit1, k=k, epsilon=None, encode_and_clean=False) if req.compare_to_truth else None
                t2 = algo.calculate(crit2, k=k, epsilon=None, encode_and_clean=False) if req.compare_to_truth else None

            values = [_truncate_negative(_avg_measure_value(v1, len(crit1))), _truncate_negative(_avg_measure_value(v2, len(crit2)))]
            true_values = None
            if req.compare_to_truth and t1 is not None and t2 is not None:
                true_values = [_truncate_negative(_avg_measure_value(t1, len(crit1))), _truncate_negative(_avg_measure_value(t2, len(crit2)))]

            measures_out.append(
                {
                    "measureKey": key,
                    "title": title,
                    "main": {
                        "categories": ["Criteria set 1", "Criteria set 2"],
                        "values": values,
                        "trueValues": true_values,
                    },
                }
            )

        models_out = []
        if req.models:
            models_out = verify_models_for_criteria_sets(
                df_full=df,
                criteria_set1=crit1,
                criteria_set2=crit2,
                models=list(req.models),
                compare_to_truth=req.compare_to_truth,
            )

        return {"measures": measures_out, "models": models_out, "notes": notes}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{e}\n\n{traceback.format_exc()}")


@app.post("/api/explain")
def explain(req: ExplainRequest):
    """
    Generate explanation for unfairness patterns
    
    If unfair_tuples and openai_api_key are provided:
    - Uses ChatGPT to analyze the problematic tuples
    - Finds patterns and clustering in the data
    - Returns meaningful insights about what makes these tuples unfair
    
    Otherwise:
    - Returns a simple explanation based on which bar has highest value
    """
    # If we have tuples and API key, use ChatGPT for intelligent explanation
    if req.unfair_tuples and req.openai_api_key:
        try:
            criterion_desc = req.criterion_description or "fairness criterion"
            explanation = analyze_unfair_tuples(
                tuples=req.unfair_tuples,
                dataset_shape=(1000, len(req.unfair_tuples[0]) if req.unfair_tuples else 10),  # estimate
                criteria_description=criterion_desc,
                api_key=req.openai_api_key,
                top_n=100  # Analyze top 100 unfair tuples
            )
            return {"explanation": explanation}
        except Exception as e:
            # Fallback to simple explanation if ChatGPT fails
            return {"explanation": f"ChatGPT analysis failed: {str(e)}. Please provide OpenAI API key or check connection."}
    
    # Fallback: simple explanation based on highest value
    if not req.values:
        return {"explanation": "No values to explain."}

    idx = int(max(range(len(req.values)), key=lambda i: req.values[i]))
    label = req.labels[idx] if idx < len(req.labels) else f"bar {idx+1}"
    val = req.values[idx]
    explanation = (
        f"The largest unfairness is in {label} (≈ {val:.3f}). "
        "This indicates higher estimated unfairness for that criteria set. "
        "Provide unfair_tuples and openai_api_key in the request for ChatGPT-powered analysis."
    )
    return {"explanation": explanation}


@app.post("/run")
def run_compat(req: RunRequest):
    return run(req)

@app.post("/explain")
def explain_compat(req: ExplainRequest):
    return explain(req)
