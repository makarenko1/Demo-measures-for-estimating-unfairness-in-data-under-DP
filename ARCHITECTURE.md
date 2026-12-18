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
│   │   ├── LeftPanel.tsx         # Configuration, selectors & results display
│   │   ├── InteractiveGraph.tsx  # Histogram + DPXPlain explanation modal
│   │   ├── PrivacyAccuracyPanel.tsx # Error-vs-budget curve beside the result
│   │   ├── Logo.tsx              # App mark (shield over unequal bars)
│   │   ├── ErrorModal.tsx        # Error dialog
│   │   └── Tooltip.tsx           # Reusable tooltip component
│   └── types/
│       └── index.ts              # TypeScript type definitions
├── backend/                      # Backend source code
│   ├── main.py                   # FastAPI server and endpoints
│   ├── dpxplain.py               # Adapted DPXPlain explanation engine
│   ├── gemini_integration.py     # Optional readability pass over an explanation
│   ├── model_verification.py     # Model verification logic
│   ├── __init__.py
│   └── measures/                 # Unfairness measure implementations
│       ├── mutual_information.py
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
App (Main orchestrator; owns the single epsilon/iterations config)
├── Logo (app mark, left of the title)
├── LeftPanel (Configuration, selectors & results display)
│   ├── Dataset upload
│   ├── Unfairness Criteria Set 1 / 2
│   ├── ConfigPanel      (the one privacy budget + iteration count)
│   ├── SelectorRow x4   (one measure at a time, radio)
│   ├── InteractiveGraph (selected measure's result)
│   ├── PrivacyAccuracyPanel (that measure's error-vs-budget curve, beside it)
│   └── "Verify unfairness with" tabs
│       ├── Machine Learning Models -> SelectorRow x2 (one model at a time)
│       └── Aggregate Queries       -> QueryWindow x2 (read-only central epsilon)
├── InteractiveGraph (Histogram visualization)
│   ├── Bar rendering + error bars
│   ├── Hover hints
│   ├── Click -> streams a DPXPlain explanation
│   └── ExplanationView (gap CI, explanation table, readability button)
└── Tooltip (Help text)
```

### Backend Modules

```
FastAPI Application
├── POST /api/run            - Main calculation endpoint (NDJSON stream)
├── POST /api/explain        - Adapted DPXPlain explanation (NDJSON stream)
├── POST /api/explain/text   - LLM paragraph for a finished explanation (always called)
├── POST /api/query          - DP aggregate queries
└── POST /run, /explain, /query (compat) - Legacy endpoints

Measure Implementations
├── MutualInformation
├── ProxyMutualInformationTVD
├── ProxyRepairMaxSat (supports chunk callbacks)
└── TupleContribution

DPXPlain (backend/dpxplain.py)
├── gap_confidence_interval()  - Phase 2, free
├── build_predicate_space()    - singleton predicates over non-criteria attributes
├── compute_influences()       - Definition 4.3, adapted
├── one_shot_topk()            - Gumbel, pure-eps
├── influence_intervals()      - Laplace
└── explain(), render_report()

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

Rendered beside the selected measure's histogram, plotting expected error against ε on log-log
axes with ε on a slider. It is the interactive counterpart of the paper's `run_experiment_3`
(relative L1 error vs ε). It used to be a third tab; with one measure running at a time it sits
next to the result it describes, so a score and the budget that bought it are read together.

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

### Explanations (adapted DPXPlain)

Clicking a measure histogram asks `/api/explain` to explain the *gap between the two criteria
sets* with an adaptation of

> Tao, Gilad, Machanavajjhala, Roy. **DPXPlain: Privately Explaining Aggregate Query Answers.**
> PVLDB 16(1):113-126, 2022. [doi:10.14778/3561261.3561271](https://doi.org/10.14778/3561261.3561271) ·
> [reference implementation](https://github.com/yuchaotao/Private-Explanation-System)

implemented in `backend/dpxplain.py`. No LLM is involved in *computing* the explanation: the
interval, the predicates and their influences are all produced locally under DP. An LLM then writes
the paragraph that presents them, on every explanation (see below).

**What the adaptation changes.** DPXPlain explains why one group of a GROUP BY scores higher than
another. Here the two aggregates it compares are the two unfairness *measure scores*, one per
criteria set:

| DPXPlain | Here |
|---|---|
| `agg(g_i(D))`, `agg(g_j(D))` | `M(Γ₁; D)`, `M(Γ₂; D)` — the selected measure on each criteria set |
| `g_i(¬p(D))`, `g_j(¬p(D))` | both become `D` minus the rows matching `p` |
| normalizer `min(\|g_i(¬p)\|,\|g_j(¬p)\|) / (max(\|g_i\|,\|g_j\|)+1)` | collapses to `\|D_¬p\| / (\|D\|+1)` |

The normalizer collapses because the two scores are computed over the *same* rows, differing only
in the criteria. It still does what the paper intends: bounded in `[0,1]`, shrinking as a
predicate removes more of the data. Nothing else about the framework changes.

**The three phases.**

1. *Phase 1* is the existing measure run — two Laplace-perturbed scores whose noise std the demo
   knows in closed form.
2. *Phase 2* is a confidence interval for the true gap, and costs **no budget**: it post-processes
   the Phase-1 release. The interval inverts the exact tail of a difference of two independent
   Laplace variables, `(b₁²e^{-t/b₁} − b₂²e^{-t/b₂})/(b₁²−b₂²)`, with the equal-scale limit
   `e^{-t/b}(1+t/(2b))`. If it contains zero, the ordering on screen may be noise — and the UI
   says so before showing any explanation.
3. *Phase 3* spends the central ε: One-shot Top-k selects the k most influential predicates, then
   a Laplace release gives each a confidence interval of influence. The paper's third step — a
   noisy binary search for a confidence interval of *rank* — is not run here; see below.

**zCDP → pure ε.** The paper works in ρ-zCDP with Gaussian noise. Everything else in this app is
pure ε-DP with Laplace, and the budget on screen is an ε, so every mechanism is its pure-ε
counterpart: Gaussian releases become Laplace. One-shot Top-k is natively pure-DP — it is k
iterated exponential mechanisms — so only the budget bookkeeping changes, from
`ε' = √(8ρ_topk/k)` to `ε' = ε_topk/k`.

**No rank interval.** Definition 4.11 makes the explanation table a 5-tuple: a predicate, a
relative-influence CI and a **rank** CI. This implementation releases the first two only, so its
table is a 3-tuple. Measured before removing it, on `adult.csv` (|P| = 93, 400 trials per
budget): with its 10% share the released interval was narrower than the whole candidate list
`[1,|P|]` in only **1.8–2.9%** of rows at every ε from 1 to 100, with a median width of the full
list at all of them. Given the *entire* budget rather than a tenth it is still trivial 96% of the
time at ε = 10 and 86% at ε = 25, and only becomes informative around ε = 100–1000. It cost its
share of Phase 3 and said nothing. The paper can afford it and we cannot: its default `ρ_Rank = 1.0` is half of Phase 3
(§5.1), zCDP's square-root composition makes the `2·k·log₂|P|` rounds cheap, and IPUMS-CPS is
~1.1M rows — together giving the Figure-1d rank intervals of about `[1,8]` out of 103 predicates.
Under linear composition on a 49k-row table none of that holds. The cost of dropping it is real
and is stated in the output: the rank CI was the paper's signal for whether the released top-k is
near the true top-k, so the report and the dialog both say the ordering is provisional.

**Budget split.** The paper's defaults (§5.1) are `ρ_Topk = 0.5`, `ρ_Influ = 0.5`, `ρ_Rank = 1.0` —
25 / 25 / 50 of a Phase-3 budget of 2.0, with `ρ_q = 0.1` on top. Those are weights on *ρ* and do
not carry over unchanged: under zCDP the per-selection budget is a square root, `√(8ρ_topk/k)`, so
a small share still buys a usable `ε'`; under pure DP it is linear, `ε_topk/k`, and a small share
is simply a small budget. With the rank intervals gone, what remains are the two steps the paper
funds equally, plus one this adaptation adds, so Phase 3 splits **40 / 40 / 20** between the top-k
selection, the influence intervals and the per-group means below.

**How big the disparity is — an added release.** The influence table says which rows carry the gap
but never how large the disparity is, and "unfairness is higher across marital-status" means little
until you see 44.6% against 4.5%. `group_breakdown()` releases, for each criteria set, the noisy
mean of the outcome per group of the grouping attribute — the paper's Phase 1 in miniature, a
group-by aggregate under DP.

This is a **new release over the data, not post-processing**, so it is paid for: `W_GROUPS` = 20% of
Phase 3. It is cheap for what it buys. Per group the count and the sum go out at `ε/2` apiece, so
one group costs `ε`; the groups partition the rows, so by parallel composition the whole group-by
also costs `ε`, not `ε` per group. The two criteria sets run over the same rows, so they compose
sequentially and halve that share between them. At ε=25 on `adult.csv` that is an expected error of
about **0.005 percentage points** on a 22k-row group — set against a 40-point spread. Small groups
advertise their own noise: a 38-row group comes back at ±2.1 points, and the report prints each
group's expected error next to its figure so the two can be compared.

Which values an attribute takes, and the outcome's range, are read off the data and treated as
public — the same observed-domain assumption `build_predicate_space` already makes, and the same one
the criteria editor makes by listing the values a user can pick from.

**Admin mode in the explanation.** `/api/explain` takes `compare_to_truth`, the same flag the
measure run and the aggregate queries use, and the UI sends the same toggle. With it on, each group
carries its non-private `trueMean`/`trueCount` and each released predicate its `trueRelInfluence`;
the dialog grows a **True** column beside the influence intervals, and the report gains one
`Admin check:` line giving a single released figure against its true value. With it off, nothing
non-private is computed, stored or sent — the request simply does not ask for it.

In admin mode those true values *do* reach the LLM, which is the one place this app sends
non-private numbers off the machine. That is deliberate and matches what admin mode means
everywhere else in the demo. The boundary that does not move: aggregates only, never rows.

Two details were forced by measurement rather than taste. The true value appears in the report
*once*, as the `Admin check:` line, not on every group — annotating every row gave the readability
pass a dozen true values to choose from and it quoted two or three about half the time. And the
prompt contains **no literal figures**, only `<angle-bracket>` placeholders: an earlier draft used
`44.6%` and `a true 44.5%` as worked examples, the model copied `44.5` into its output, and the
invented-number guard correctly refused it — 5 refusals in 12 runs, all self-inflicted. After the
placeholders: 1 in 12.

**Influence sensitivity.** Proposition 4.4's constants (4, 4·A_max, 16·A_max) rely on a step this
adaptation cannot take: for COUNT and SUM the paper collapses the difference-of-differences into a
single aggregate over the rows `p` selects, which only works because a sum is additive over its
rows. An unfairness measure is not, so the four terms are bounded separately, giving
`Δ_Inf = 4·(Δ₁+Δ₂)` where `Δ_t` is the measure's own per-reported-value sensitivity. That is the
paper's bound with its additivity shortcut removed, and it costs exactly the factor of 2 that
shortcut saved.

**Cost.** Scoring the predicate space costs two non-private measure evaluations per candidate, so
`/api/explain` streams NDJSON progress and the UI shows a progress bar. For the TVD, MI and
Contribution measures this is seconds; Repair-MaxSAT is far slower and scales with the dataset.
Those evaluations never leave the process — only the top-k selection and the noisy influences are
released.

**Duplicate predicates.** Real tables carry the same variable twice: in `adult.csv`,
`education = 9` and `education-num = 13` select the same 8,025 rows and so have identical
influence, and a top-3 could spend two slots saying one thing. `build_predicate_space` now merges
predicates whose row-sets are identical, keeping the first and listing the rest as `aliases`
(109 → 93 candidates on `adult.csv`; 0 merges on `census.csv` and `healthcare.csv`).

> **This prune is not free post-processing.** Whether two columns select the same rows is a fact
> about the data: on two neighbouring datasets the equivalence can hold in one and fail in the
> other, which changes the candidate space and therefore the support of the selection — an output
> possible under `D` and impossible under `D'` is unbounded privacy loss, not ε-bounded.
> Propose-test-release does not rescue it, since exact equality breaks on one row. It is
> defensible here only because it rests on the assumption this demo already makes, and that
> Definition 3.3 requires: that the **schema** is public. The space is already built from
> `df.columns` and each column's observed domain, treated as public rather than as a release;
> "these two columns are two encodings of one variable" is a fact of the same kind, which a real
> analyst takes from the codebook. The strictly-correct version declares the equivalence in the
> schema instead of inferring it — pass `dedupe=False` and merge upstream.

**The written paragraph — not optional.** Every explanation posts its finished report to
`/api/explain/text`, which asks Gemini for the paragraph shown at the top of the dialog; the
DPXPlain table is printed underneath as the evidence. The input is already a DP release, so this is
post-processing: no extra budget, no record, and nothing about it needs admin mode.

The output follows the house style the pre-DPXPlain Gemini explanations used — one paragraph,
simple English, short sentences, no jargon, no headings or lists, and explicit wherever the privacy
noise is too large to conclude anything — but **three to five sentences**, and it is told not to
restate what the reader can already see. That covers the two scores, which is higher, the gap, the
measure, the criteria and the budget's value or split (all on the chart beside it); the
per-predicate intervals (in the table below it); and two sentences printed in that table's own
footnote — that the ordering is provisional or the intervals overlap, and any advice to raise ε or
use a larger dataset. Repeating any of them is what made earlier versions read as though they had
said nothing. What is left for the paragraph is the verdict, the interval for the gap itself, and
the size of the candidate space.

The first sentence must carry the verdict's two conclusions as they stand: measured over 10 live
runs across both verdict kinds, 10/10 led with the verdict, stayed inside 3–5 sentences, wrote
neither banned sentence, and neither inverted the verdict nor invented a cause. Earlier drafts did
each of those once — one reported "nothing explains the gap" against a verdict that had named one,
and one reported the top-k count as the candidate-space size — which is why the prompt now forbids
swapping the verdicts by name and points at the "All N candidate predicates were scored" line
explicitly.

It is a summary of the table under it, so dropping detail is expected; dropping a caveat while
keeping the claim it qualifies is not, which is why the prompt says to drop a predicate rather than
present a zero-spanning interval as established, and never to call an interval zero-spanning unless
the report does. The result is checked against the original and a rewrite that states a number the
original does not is retried once, then refused — this is not hypothetical, an early run turned a
released score of `0.0015` into `0.0115` while claiming only to have re-worded. Because the step is
mandatory, a refusal is not a dead end: the UI falls back to the computed report on its own, which
is the same explanation without the prose. Requires `GEMINI_API_KEY` in `backend/.env` (gitignored)
or the environment; model `gemini-2.5-flash`, overridable with `GEMINI_EXPLAIN_MODEL`. The
integration calls the REST API directly — no SDK.

### Admin Mode
When enabled:
- Displays both noisy (with DP) and true (without DP) values
- Ground truth values shown in darker color on the left
- Noisy values shown in lighter color on the right
- Legend displays color scheme
- Allows comparison between private and non-private results
