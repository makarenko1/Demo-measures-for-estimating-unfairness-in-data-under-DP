# Architecture Overview

## Project Structure

This is a demonstration application for estimating unfairness in datasets under differential privacy (DP). It consists of a React/TypeScript frontend and a Python FastAPI backend.

```
.
├── src/                          # Frontend source code
│   ├── App.tsx                   # Main application component
│   ├── main.tsx                  # React entry point
│   ├── api.ts                    # API client functions
│   ├── index.css                 # Global styles
│   ├── components/
│   │   ├── LeftPanel.tsx         # Parameter configuration & results display
│   │   ├── InteractiveGraph.tsx  # Histogram visualization component
│   │   └── Tooltip.tsx           # Reusable tooltip component
│   └── types/
│       └── index.ts              # TypeScript type definitions
├── backend/                      # Backend source code
│   ├── main.py                   # FastAPI server and endpoints
│   ├── model_verification.py     # Model verification logic
│   ├── __init__.py
│   └── measures/                 # Unfairness measure implementations
│       ├── proxy_mutual_information_tvd.py
│       ├── proxy_repair_maxsat.py
│       ├── tuple_contribution.py
│       └── __init__.py
├── data/                         # Sample datasets (CSV files)
└── package.json, tsconfig.json   # Frontend configuration
```

## Data Flow

### 1. User Interaction Flow
```
User uploads CSV 
  ↓
Adds fairness criteria (protected attribute, response attribute, admissible set)
  ↓
Configures measures (epsilon for DP, k for tuple contribution)
  ↓
Runs measures → Backend calculates fairness metrics
  ↓
Optionally runs model verification
  ↓
Views histograms and can click for explanations
```

### 2. API Request/Response Flow

**Request:**
```json
{
  "csv_text": "...",
  "criteria1": [{"a": "col1", "b": "col2", "c": "col3"}],
  "criteria2": [{"a": "col4", "b": "col5", "c": ""}],
  "measures": [
    {"key": "mi_proxy_tvd", "epsilon": 1.0},
    {"key": "repair_maxsat", "epsilon": 1.0}
  ],
  "models": ["random_forest"],
  "compare_to_truth": true
}
```

**Response:**
```json
{
  "measures": [
    {
      "measureKey": "mi_proxy_tvd",
      "title": "TVD-based Unfairness",
      "main": {
        "categories": ["Criteria set 1", "Criteria set 2"],
        "values": [0.234, 0.456],
        "trueValues": [0.200, 0.400],
        "stdValues": [0.012, 0.031]
      }
    }
  ],
  "models": [...],
  "notes": ["Rows: 1000", "Columns: 15"]
}
```

## Component Architecture

### Frontend Components

```
App (Main orchestrator)
├── LeftPanel (Parameter UI & results display)
│   ├── Dataset upload
│   ├── Criteria configuration
│   ├── Measure configuration
│   ├── Model configuration
│   ├── InteractiveGraph (Measure results)
│   └── InteractiveGraph (Model results)
├── InteractiveGraph (Histogram visualization)
│   ├── Bar rendering
│   ├── Hover hints
│   ├── Click handlers for explanations
│   └── Legend (admin mode)
└── Tooltip (Help text)
```

### Backend Modules

```
FastAPI Application
├── POST /api/run - Main calculation endpoint
├── POST /api/explain - Explanation generation
├── POST /run (compat) - Legacy endpoint
└── POST /explain (compat) - Legacy endpoint

Measure Implementations
├── ProxyMutualInformationTVD
├── ProxyRepairMaxSat (supports chunk callbacks)
└── TupleContribution

Model Verification
└── verify_models_for_criteria_sets()
```

## Key Concepts

### Fairness Criteria
A fairness criterion is defined by 2-3 columns:
- **Protected attribute (a)**: The attribute being protected (e.g., "gender")
- **Response attribute (b)**: The outcome we want to be fair (e.g., "hired")
- **Admissible set (c)**: Optional attributes we're allowed to condition on (e.g., "education")

Format: `"a" independent of "b", given "c"`

### Differential Privacy (DP)
- **Epsilon (ε)**: Controls privacy-utility trade-off. Lower ε = more privacy, less accuracy
- Laplace noise is added to results based on ε
- Higher ε values are less private but more accurate
- Each measure/model is computed over several repetitions; the reported score is their mean and
  `stdValues` carries the std of a single ε-DP release, drawn as an error bar
- For the **measures** that std is exact, derived from the measure's own L1 sensitivity
  (`√2 · sensitivity / (ε · |criteria|)`), so it is correct from the first iteration
- For the **models** the noise enters during training (diffprivlib / DP-SGD), so there is no
  closed form and the std is estimated across repetitions - at least two are needed

### Three Unfairness Measures

1. **TVD-based Unfairness** (Mutual Information Proxy)
   - Uses Total Variation Distance (TVD) as a proxy
   - Measures dependence between protected and response attributes
   - Fast computation

2. **Repair-based Unfairness** (MaxSAT Proxy)
   - Uses MaxSAT solver to find minimal repairs
   - Measures how much data modification is needed for fairness
   - Supports chunk-based processing for large datasets
   - Interactive histogram updates when running

3. **Contribution-based Unfairness** (Tuple Contribution)
   - Ranks tuples by their contribution to unfairness
   - Parameterizable by k (number of top tuples to consider)
   - Identifies problematic data records

### Privacy-Accuracy Trade-off panel

A third tab beside *Machine Learning Models* and *Aggregate Queries*, plotting expected error
against ε on log-log axes with ε on a slider. It is the interactive counterpart of the paper's
`run_experiment_3` (relative L1 error vs ε).

Nothing is re-measured when the slider moves. Each measure perturbs a deterministic value with
one Laplace(b) draw and `E|Laplace(b)| = b`, so the expected error of a release is `C/ε` with
`C = b(ε₀)·ε₀` — a constant the UI derives from the noise std already reported with each score.
Every curve is therefore a straight line of slope −1, drawn with no extra DP release.

That is a correctness property, not an optimisation: re-running the measure at each slider
position would spend ε per step and compose, so a single drag would leak far more than any
release the demo makes. The shaded band is the 10th–90th percentile of `|Laplace(b)|`
(`b·ln(1/(1−p))`), which unlike the paper's min-max envelope does not widen with the number of
repetitions. Admin mode divides by the non-private value to show relative error; without it the
panel shows absolute error, which needs no denominator.

Hollow markers are the measured runs, at the budget each measure actually ran at (reported per
result as `epsilon`, since the ε input can be edited without re-running). `measuredError` carries
the mean of `|release − truth|` over the repetitions, plus the observed min/max — deliberately the
mean of the *errors* of individual releases, not the error of their mean, which would sit a factor
of √runs below the curve it is being compared against. Admin mode only; it needs the truth.

### Explanations (Gemini)

Clicking a measure histogram asks `/api/explain` for a written explanation. Which data the
backend may use depends on the mode, because one of the two paths sends actual records:

| | Admin mode | Private mode |
|---|---|---|
| Sent to the LLM | Example rows + the DP release | **Only** the DP release: noisy scores, their exact noise std, ε, criteria column names, dataset dimensions |
| Backend function | `analyze_unfair_tuples(release=...)` | `explain_from_dp_release()` |
| Answers | Both parts: what the scores say, *then* which kinds of records drive it | What the score means, which criteria set is worse, and whether the gap exceeds the privacy noise |

Admin mode **adds** the release reading to the tuple analysis rather than replacing it, in one
call: the release block is ~750 characters against a tuple list of ~24,000, so it grows the
prompt about 3% and the median response time from ~1.0s to ~1.3s. The reply comes back under two
headings, *What the scores say* and *What drives it*.

One branch needs care. When the local clustering heuristic finds no dominant group it used to
return a fixed sentence with no LLM call at all, which would have silently dropped the release
half. It now routes through `explain_from_dp_release(records_examined=True)` and appends that
sentence — the flag matters because the default prompt tells the reader records are unavailable,
which is false there: they were examined locally and simply had no pattern.

Private-mode explanations are appended with a footer stating that no records were sent, so the
two are always distinguishable. Requires `GEMINI_API_KEY` in `backend/.env` (gitignored) or the
environment; without it both paths fall back to a plain numeric summary. Model: `gemini-2.5-flash`,
overridable with `GEMINI_EXPLAIN_MODEL`. The integration calls the REST API directly - no SDK.

### Admin Mode
When enabled:
- Displays both noisy (with DP) and true (without DP) values
- Ground truth values shown in darker color on the left
- Noisy values shown in lighter color on the right
- Legend displays color scheme
- Allows comparison between private and non-private results
