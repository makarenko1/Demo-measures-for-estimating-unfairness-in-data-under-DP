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
        "trueValues": [0.200, 0.400]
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
- **Epsilon (ε)**: Controls privacy-utility tradeoff. Lower ε = more privacy, less accuracy
- Laplace noise is added to results based on ε
- Higher ε values are less private but more accurate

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

### Admin Mode
When enabled:
- Displays both noisy (with DP) and true (without DP) values
- Ground truth values shown in darker color on the left
- Noisy values shown in lighter color on the right
- Legend displays color scheme
- Allows comparison between private and non-private results
