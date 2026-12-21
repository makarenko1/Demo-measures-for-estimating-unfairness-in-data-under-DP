"""
dpxplain.py -- adapted DPXPlain for unfairness measures.

Implements the three-phase framework of

    Yuchao Tao, Amir Gilad, Ashwin Machanavajjhala, Sudeepa Roy.
    "DPXPlain: Privately Explaining Aggregate Query Answers."
    PVLDB 16(1): 113-126, 2022.  doi:10.14778/3561261.3561271
    Reference implementation: github.com/yuchaotao/Private-Explanation-System

adapted so that the two aggregates DPXPlain compares are the two *unfairness
measure scores* of this demo -- one per unfairness criteria set -- instead of
two groups of a GROUP BY query.

WHAT THE ADAPTATION CHANGES
---------------------------
DPXPlain answers "why is group a_i's aggregate larger than group a_j's?".  Here
the question is "why is the unfairness score of criteria set 1 larger than the
score of criteria set 2?".  Both scores are computed by the *same* measure over
the *same* rows, differing only in the criteria they are evaluated against, so:

  * agg(g_i(D)) and agg(g_j(D))   ->   M(Gamma_1; D) and M(Gamma_2; D)
  * g_i(-p(D)), g_j(-p(D))        ->   both become D minus the rows matching p,
                                       because the two scores share their rows.

That row-sharing collapses the paper's normalizing factor
min(|g_i(-p)|,|g_j(-p)|) / (max(|g_i|,|g_j|)+1) to |D_-p| / (|D|+1), which is
still the quantity the paper intends: bounded in [0,1], shrinking towards 0 as
the predicate removes more of the data, and constant across predicates in its
denominator.  Nothing else about the framework is changed.

WHAT THE ADAPTATION KEEPS
-------------------------
Phase 1 (noisy release), Phase 2 (confidence interval for the user question,
Section 4.1), and Phase 3 (one-shot top-k by Gumbel noise, Section 4.3.1; a
Gaussian->Laplace confidence interval of influence, Section 4.3.2).

WHAT THE ADAPTATION DROPS
-------------------------
The confidence interval of rank (Section 4.3.3) -- the fourth and fifth elements
of Definition 4.11.  The explanation table here is a 3-tuple
(p_u, I^L_relinf_u, I^U_relinf_u), not the paper's 5-tuple.

Measured before removing it, on adult.csv (|P| = 93, 400 trials per budget):
with its 10% share the released interval was narrower than the whole candidate
list [1, |P|] in only 1.8% - 2.9% of rows at every epsilon from 1 to 100, and
its median width was the full list at all of them.  Handed the *entire* budget
instead of a tenth it is still trivial 96% of the time at epsilon = 10 and 86%
at epsilon = 25, and only becomes informative around epsilon = 100 (median width
67 of 93) to epsilon = 1000 (median width 4) -- far outside anything this demo
runs.  The paper can afford what we cannot -- its default rho_Rank = 1.0 is half of the
Phase-3 budget (Section 5.1), zCDP's square-root composition makes the
2 * k * log2|P| rounds cheap, and IPUMS-CPS is ~1.1M rows; together those give
the Figure-1d rank intervals of about [1, 8] out of 103 predicates.  Under
linear composition on a 49k-row table none of that holds.  That budget now goes
to selection and the influence intervals, the two outputs a reader acts on.

Losing it does cost something real: the rank CI was the paper's signal for
whether the released top-k is close to the true top-k.  Without it the report
says plainly that the ordering is provisional.

zCDP -> PURE EPSILON-DP
-----------------------
The paper works in rho-zCDP with Gaussian noise.  This demo is pure
epsilon-DP with Laplace noise everywhere else -- the measures, the aggregate
queries, the privacy-accuracy trade-off curve -- and the budget the user sets is
an epsilon.  Translating DPXPlain into zCDP here would make the one number on
screen mean two different things in two places, so every mechanism below is its
pure-epsilon counterpart instead:

  * Gaussian release of an influence  ->  Laplace release of the same influence.
  * One-shot top-k.  Already a pure-DP mechanism in its original form [Durfee &
    Rogers, NeurIPS'19]: adding Gumbel(2*Delta/eps') noise and taking the k
    largest is k iterated exponential mechanisms, so it is (k*eps')-DP.  The
    paper sets eps' = sqrt(8*rho_topk/k) to land on rho_topk-zCDP; we set
    eps' = eps_topk/k to land on eps_topk-DP.  The noise scale is 2*Delta/eps'
    in both.
  * The binary-search slack xi.  The paper picks it from the Gaussian tail,
    sigma*sqrt(2*ln(N/(1-beta))); the Laplace tail P[|Lap(b)|>t] = exp(-t/b)
    gives b*ln(N/(1-beta)) for the same failure probability.

Each mechanism's privacy proof carries over unchanged -- only the noise family
and the budget bookkeeping differ.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

# Relative when imported as part of the `backend` package (how the server runs),
# absolute when this module is exercised directly from the backend directory.
try:  # pragma: no cover - import shim only
    from .measures.mutual_information import MutualInformation
    from .measures.proxy_mutual_information_tvd import ProxyMutualInformationTVD
    from .measures.proxy_repair_maxsat import ProxyRepairMaxSat
    from .measures.tuple_contribution import TupleContribution
except ImportError:  # pragma: no cover
    from measures.mutual_information import MutualInformation
    from measures.proxy_mutual_information_tvd import ProxyMutualInformationTVD
    from measures.proxy_repair_maxsat import ProxyRepairMaxSat
    from measures.tuple_contribution import TupleContribution


# Split of the Phase-3 budget between selecting the top-k and the influence
# intervals.  There is no third share: the rank intervals are not computed here
# (see WHAT THE ADAPTATION DROPS in the module docstring).
#
# The paper's own defaults (Section 5.1) are rho_Topk = 0.5, rho_Influ = 0.5 and
# rho_Rank = 1.0 -- 25% / 25% / 50% of a Phase-3 budget of 2.0, with rho_q = 0.1
# on top for the query itself.  Those are weights on *rho* and do not carry over
# unchanged: under zCDP the k selections of One-shot Top-k compose as
# k*(eps'^2/8), so the per-selection budget is eps' = sqrt(8*rho_topk/k) -- a
# square root, which stays usable even when rho_topk is a small share of the
# total.  Under pure DP the same k selections compose linearly, eps' =
# eps_topk/k, and a small share is simply a small budget.
#
# With the rank intervals gone, what remains are the two steps the paper funds
# equally (rho_Topk = rho_Influ), so they split the whole of Phase 3 the same
# way, with the freed rank share folded in.
# Re-weighted when k dropped to 1. These shares are smaller than the 40/40 they
# replace, and both steps still came out ahead: One-shot Top-k divides its share
# by k, so k=1 at 0.25 gives a per-selection 0.25*eps against 0.40*eps/3 = 0.133*eps
# before, and the influence interval's scale is sensitivity*k/eps, so 1/0.25 beats
# 3/0.40 by the same near-2x. Naming one driver well is worth more than ranking
# three badly -- measured, the true top driver was selected 18% of the time at k=3
# and 62% at k=1, both at eps=10.
#
# Re-weighted again when the driver's own rates (driver_breakdown) were taken out
# of the explanation. They cost 35% of every explanation's budget but were only
# printed when a driver was named, which at demo budgets is the minority of runs;
# that share now goes to the two steps that decide whether a driver can be named.
# Simulated with this module's own mechanisms (4,000 clicks, Adult, TVD,
# education-num vs sex): at eps=3 a selection-heavy split names a real driver in
# about a third of clicks, against about a tenth for an interval-heavy one.
#
# W_COUNT pays for one noisy row count: how many rows the named predicate holds.
# It is spent only for measures whose influence carries the |D_-p|/(|D|+1)
# normaliser (see NORMALISED_MEASURES), so that the share of the gap can be
# stated literally instead of scaled down by the rows the predicate removes.
#
# The influence of the selected predicate is released in two parts instead of
# one: A, what its rows add to the HIGHER set's score, and B, what they add to
# the LOWER set's (influence = A - B). Delta_Inf is the sum of the two parts'
# sensitivities, so at the same total budget the influence derived as A - B is
# no noisier than a single release of it -- slightly less, in fact -- and the
# two parts come with it: the explanation can then say HOW the rows carry the
# gap (adding disparity to one set, or masking it in the other), which neither
# score shows. Simulated with this module's mechanisms, this beat releasing the
# influence plus one part (Healthcare Repair eps=10: 49% vs 32% of clicks name
# a real driver; Adult TVD eps=3: 19% vs 15%).
#
# Every share is spent on every click (no skipping), so the cost of an
# explanation is always exactly the configured epsilon.
W_TOPK = 0.45
W_PART_HI = 0.25
W_PART_LO = 0.25
W_COUNT = 0.05
W_INFLU_CI = W_PART_HI + W_PART_LO   # the influence interval is derived from the two parts
W_DRIVER = 0.0   # driver_breakdown is no longer released; kept at 0 for the budget record
W_TOTAL = W_TOPK + W_PART_HI + W_PART_LO + W_COUNT

# Measures whose sensitivity is a function of the row count (TVD: 16/n, MI:
# ~(2/n) log n, Contribution: ~k/n). For them the influence MUST keep the
# DPXPlain normaliser |D_-p|/(|D|+1): M(D_-p) is evaluated on fewer rows, so
# one tuple can move it by delta(|D_-p|) > delta(|D|), and it is the normaliser
# that brings that back under the bound. Repair's sensitivity is a constant
# (2 per criterion), so for Repair the normaliser buys nothing and only doubles
# the noise: there it is dropped and Delta_Inf halves (see influence_sensitivity).
NORMALISED_MEASURES = {"mi_proxy_tvd", "mutual_information_baseline", "tuple_contribution"}


# Columns that identify people rather than describe them never become
# explanation predicates, whatever their domain size ("last_name = 8" names no
# group a reader can act on). A decision about the schema, so public.
_IDENTIFIER_COL = re.compile(
    r"(^|[_\-\s])(id|ids|ssn|uuid|name|names|first_?name|last_?name|surname|email|phone|address|zip(code)?)$",
    re.IGNORECASE,
)

# Value labels for label-encoded datasets (public codebooks, e.g. the UCI Adult
# schema). A codebook applies to a frame that has all of its columns.
_CODEBOOK_DIR = Path(__file__).resolve().parent / "codebooks"

# An attribute with more distinct values than this is treated as non-categorical
# and contributes no predicates.  Definition 3.3 requires dom(A) to be discrete,
# finite and *data-independent*; a column with hundreds of distinct values is
# none of those in practice, and each of its values would also cost one full
# re-evaluation of the measure.  This bounds the predicate space P, it does not
# prune it: every value of every attribute that qualifies is scored.
MAX_DOMAIN_SIZE = 50


@dataclass(frozen=True)
class Predicate:
    """A single explanation predicate A = a (Definition 3.3 with l = 1).

    The paper's experiments also fix l = 1 and use every singleton predicate as
    the set P, so this matches its evaluated setting rather than narrowing it.
    """

    attr: str
    value: Any
    # Other predicates that select exactly the same rows, so carry exactly the
    # same influence. Kept so the table can name them instead of spending a
    # top-k slot on each. Empty unless build_predicate_space deduplicated.
    aliases: tuple = ()

    @property
    def label(self) -> str:
        return f"{self.attr} = {self.value}"

    @property
    def full_label(self) -> str:
        """The label plus any predicate that is the same rows under another name."""
        if not self.aliases:
            return self.label
        return f"{self.label} (= {', '.join(self.aliases)})"


@dataclass
class ExplanationRow:
    """One row of the explanation table (Definition 4.11 less its rank CI)."""

    predicate: str
    rel_influence_lo: float
    rel_influence_hi: float


# --------------------------------------------------------------------------
# Measure evaluation
# --------------------------------------------------------------------------

def _build_measure(measure_key: str, df: pd.DataFrame):
    if measure_key == "mutual_information_baseline":
        return MutualInformation(data=df)
    if measure_key == "mi_proxy_tvd":
        return ProxyMutualInformationTVD(data=df)
    if measure_key == "tuple_contribution":
        return TupleContribution(data=df)
    if measure_key == "repair_maxsat":
        return ProxyRepairMaxSat(data=df)
    raise ValueError(f"Unknown measure key: {measure_key}")


def measure_value(
    measure_key: str,
    df: pd.DataFrame,
    criteria: list,
    tuple_k: Optional[int] = None,
) -> float:
    """The non-private score of one measure on one criteria set.

    Non-private on purpose: these are the intermediate values the influence
    function is built from, exactly as in DPXPlain, where Inf(p) is a function
    of the true data and only its *release* is privatised.  Nothing computed
    here leaves this process except through one of the Phase-3 mechanisms.
    """
    if not criteria or df is None or len(df) == 0:
        return 0.0
    algo = _build_measure(measure_key, df)
    if measure_key == "tuple_contribution":
        total = algo.calculate(
            criteria, k=int(tuple_k or 200), epsilon=None, encode_and_clean=False
        )
    else:
        total = algo.calculate(criteria, epsilon=None, encode_and_clean=False)
    return float(total) / float(max(1, len(criteria)))


def measure_sensitivity(
    measure_key: str,
    df: pd.DataFrame,
    criteria: list,
    tuple_k: Optional[int] = None,
) -> float:
    """Delta of one *reported* measure value: its L1 sensitivity / |criteria|.

    Read from the measure itself rather than restated here, so it tracks any
    change to a measure's own sensitivity analysis.  A throwaway epsilon is
    passed only because `last_sensitivity` is set on the private path; the noisy
    value it returns is discarded.
    """
    if not criteria or df is None or len(df) == 0:
        return 0.0
    algo = _build_measure(measure_key, df)
    if measure_key == "tuple_contribution":
        algo.calculate(criteria, k=int(tuple_k or 200), epsilon=1.0, encode_and_clean=False)
    else:
        algo.calculate(criteria, epsilon=1.0, encode_and_clean=False)
    sens = getattr(algo, "last_sensitivity", None)
    if sens is None:
        return 0.0
    return float(sens) / float(max(1, len(criteria)))


# --------------------------------------------------------------------------
# Phase 2 -- confidence interval for the user question (Section 4.1)
# --------------------------------------------------------------------------

def _laplace_diff_tail(t: float, b1: float, b2: float) -> float:
    """P[|Lap(0,b1) - Lap(0,b2)| > t] for independent draws.

    The characteristic function of the difference is
        1 / ((1 + b1^2 s^2)(1 + b2^2 s^2)),
    whose partial-fraction expansion makes the density a signed mixture of two
    Laplace densities.  Integrating the tail of that mixture gives

        b1 != b2 :  (b1^2 e^{-t/b1} - b2^2 e^{-t/b2}) / (b1^2 - b2^2)
        b1 == b2 :  e^{-t/b} (1 + t/(2b))              [the limiting case]

    Both equal 1 at t = 0 and decay monotonically, so a bisection on t inverts
    them safely.
    """
    if t <= 0:
        return 1.0
    if b1 <= 0 and b2 <= 0:
        return 0.0
    if b1 <= 0:
        return math.exp(-t / b2)
    if b2 <= 0:
        return math.exp(-t / b1)
    if abs(b1 - b2) < 1e-12 * max(b1, b2):
        b = 0.5 * (b1 + b2)
        return math.exp(-t / b) * (1.0 + t / (2.0 * b))
    n1, n2 = b1 * b1, b2 * b2
    return (n1 * math.exp(-t / b1) - n2 * math.exp(-t / b2)) / (n1 - n2)


_MEAN_NOISE_CACHE: dict = {}


def _mean_noise_margin(b1: float, b2: float, runs: int, gamma: float) -> float:
    """Gamma-quantile of |mean of `runs` Lap(b1) - mean of `runs` Lap(b2)|.

    The score on screen is the average of `runs` independent releases, so the
    noise on it is not a single Laplace draw: its spread is sqrt(runs) smaller
    and its tails are lighter. There is no closed form, so the quantile is taken
    from a fixed-seed simulation of the noise alone -- a function of b1, b2 and
    runs only, with no data in it, so it is post-processing like the rest of
    Phase 2.
    """
    key = (round(b1, 15), round(b2, 15), int(runs), round(float(gamma), 6))
    if key not in _MEAN_NOISE_CACHE:
        rng = np.random.default_rng(20240611)
        n = 200_000
        d = rng.laplace(0.0, max(b1, 0.0) or 1e-300, (n, runs)).mean(axis=1) - rng.laplace(
            0.0, max(b2, 0.0) or 1e-300, (n, runs)
        ).mean(axis=1)
        _MEAN_NOISE_CACHE[key] = float(np.quantile(np.abs(d), float(gamma)))
    return _MEAN_NOISE_CACHE[key]


def gap_confidence_interval(
    v1: float, v2: float, b1: float, b2: float, gamma: float = 0.95, runs: int = 1
) -> tuple:
    """Gamma-level CI for the true gap o_1 - o_2, from the released scores alone.

    This is Problem 1: the interval costs *no* privacy budget, because it is a
    post-processing of the Phase-1 release (Proposition 2.9).  The centre is the
    observed noisy gap and the margin is the (1-gamma) quantile of the noise on
    that gap, inverted numerically from `_laplace_diff_tail`.

    `runs` is how many independent releases were averaged into each score. The
    demo averages its iterations, and treating that mean as a single Laplace draw
    made this interval about sqrt(runs) too wide.
    """
    centre = float(v1) - float(v2)
    b1, b2 = float(max(0.0, b1)), float(max(0.0, b2))
    if b1 <= 0 and b2 <= 0:
        return centre, centre
    if int(runs) > 1:
        margin = _mean_noise_margin(b1, b2, int(runs), gamma)
        return centre - margin, centre + margin
    target = 1.0 - float(gamma)
    lo, hi = 0.0, 8.0 * max(b1, b2) + 1e-9
    while _laplace_diff_tail(hi, b1, b2) > target:
        hi *= 2.0
        if hi > 1e12:
            break
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _laplace_diff_tail(mid, b1, b2) > target:
            lo = mid
        else:
            hi = mid
    margin = 0.5 * (lo + hi)
    return centre - margin, centre + margin


# --------------------------------------------------------------------------
# Phase 3 -- the influence function (Section 4.2)
# --------------------------------------------------------------------------

def build_predicate_space(
    df: pd.DataFrame,
    criteria_attrs: set,
    max_domain: int = MAX_DOMAIN_SIZE,
    dedupe: bool = True,
) -> list:
    """Every singleton predicate A = a over the attributes not named by the criteria.

    Attributes appearing in either criteria set are excluded, mirroring
    Definition 3.3's exclusion of A_gb and A_agg: they define the question, so
    they cannot also explain it.

    DEDUPLICATION.  Real tables carry the same variable twice.  In adult.csv
    `education = 9` and `education-num = 13` are the same 8,025 rows, so they
    have byte-identical influence, and a top-3 can spend two of its three slots
    saying one thing.  With `dedupe` the duplicates collapse into one predicate
    that carries the others as `aliases`.

    PRIVACY STATUS -- read before trusting the epsilon.  Whether two columns
    select the same rows is a fact about the data, so this prune is *not* free
    post-processing.  On two neighbouring datasets the duplicate relationship
    can hold in one and fail in the other, which changes the candidate space and
    so the support of the selection: an output possible under D and impossible
    under D' is unbounded privacy loss, not epsilon-bounded.  Propose-test-
    release does not rescue it either, since exact equality is maximally fragile
    -- one row breaks it.

    What makes it defensible here is that it rests on the assumption this demo
    already makes and Definition 3.3 actually requires: that the *schema* is
    public.  The space is built from `df.columns` and the observed domain of
    each column, which is already treated as public rather than as a release;
    "these two columns are two encodings of one variable" is a fact of the same
    kind, and a real analyst knows it from the codebook rather than from the
    rows.  The strictly-correct version takes the equivalence from a declared
    schema instead of inferring it, which is a config change, not an algorithm
    change -- pass `dedupe=False` and declare the merge upstream to get there.
    """
    preds: list = []
    cb = codebook_for(df)
    excluded = set(cb.get("explain_exclude", [])) if cb else set()
    # Two encodings of one variable: if the question names one, the other cannot
    # explain it ("education = Bachelors" explaining a gap across education-num).
    for group in (cb.get("same_variable", []) if cb else []):
        if set(group) & set(criteria_attrs):
            excluded |= set(group)
    for col in df.columns:
        if col in criteria_attrs or col in excluded:
            continue
        # Identifier columns (names, ids, ssn) describe no group anyone can act on.
        if _IDENTIFIER_COL.search(str(col)):
            continue
        values = pd.unique(df[col].dropna())
        if len(values) < 2 or len(values) > max_domain:
            continue
        for v in sorted(values, key=lambda x: str(x)):
            preds.append(Predicate(attr=col, value=v))

    if not dedupe or not preds:
        return preds

    # Group by the exact set of rows selected. Hashing the mask rather than
    # holding it keeps this O(|P|) in memory instead of O(|P| x n).
    first: dict = {}
    order: list = []
    alias_of: dict = {}
    for p in preds:
        key = hashlib.blake2b(
            np.ascontiguousarray((df[p.attr] == p.value).to_numpy(dtype=bool)).tobytes(),
            digest_size=16,
        ).digest()
        if key in first:
            alias_of.setdefault(first[key], []).append(p.label)
        else:
            first[key] = p
            order.append(p)

    return [
        Predicate(attr=p.attr, value=p.value, aliases=tuple(alias_of.get(p, ())))
        for p in order
    ]


def influence_sensitivity(delta1: float, delta2: float, normalised: bool = True) -> float:
    """Delta_Inf for the adapted influence function.

    Proposition 4.4 gives 4, 4*A_max and 16*A_max for COUNT, SUM and AVG.  Those
    constants come from a step this adaptation cannot take: for COUNT and SUM the
    paper *collapses* the numerator
        (agg(g_i(D)) - agg(g_j(D))) - (agg(g_i(-p(D))) - agg(g_j(-p(D))))
    into agg(g_i(p(D))) - agg(g_j(p(D))), a difference of two aggregates over
    only the rows p selects, because a sum is additive over a partition of its
    rows.  An unfairness measure is not additive -- removing rows changes a
    distribution, a repair, or a ranking globally -- so the four terms have to be
    bounded separately:

        one tuple moves M(Gamma_1;D)      by <= delta1
                        M(Gamma_2;D)      by <= delta2
        and, when that tuple does not satisfy p, so that D_-p changes too,
                        M(Gamma_1;D_-p)   by <= delta1
                        M(Gamma_2;D_-p)   by <= delta2

    giving 2*(delta1+delta2) for the numerator.  The paper's lemma that
    multiplying by the normalizing factor doubles a term's sensitivity then
    gives Delta_Inf = 4*(delta1+delta2).

    So this is the paper's bound with its additivity shortcut removed, which
    costs exactly the factor of 2 that shortcut saved: substituting a COUNT's
    delta = 1 for both measures returns 8 where Proposition 4.4 returns 4.  It is
    a valid bound for any measure, and a conservative one -- erring towards more
    noise, never less.

    `normalised=False` is for measures whose delta does not depend on the row
    count (Repair). Without the normaliser the numerator bound 2*(delta1+delta2)
    is the whole sensitivity, and it holds on D_-p as well as on D because delta
    is the same constant on both. For row-count-dependent measures it would not:
    delta(|D_-p|) > delta(|D|), which is what the normaliser compensates for.
    """
    base = 2.0 * (abs(float(delta1)) + abs(float(delta2)))
    return 2.0 * base if normalised else base


def compute_influences(
    measure_key: str,
    df: pd.DataFrame,
    crit1: list,
    crit2: list,
    predicates: list,
    base_gap: float,
    tuple_k: Optional[int] = None,
    progress: Optional[Callable[[int, int], bool]] = None,
    normalised: bool = True,
) -> list:
    """Inf(p) for every candidate predicate (Definition 4.3, adapted).

        Inf(p) = [ (M_1(D) - M_2(D)) - (M_1(D_-p) - M_2(D_-p)) ] * |D_-p| / (|D|+1)

    Costs two non-private measure evaluations per predicate.  `progress` is
    called as (done, total) after each predicate and may return False to abort,
    in which case the influences computed so far are returned short.
    """
    n = len(df)
    out: list = []
    total = len(predicates)
    for i, p in enumerate(predicates):
        keep = df[df[p.attr] != p.value]
        if len(keep) == 0:
            out.append(0.0)
        else:
            m1 = measure_value(measure_key, keep, crit1, tuple_k)
            m2 = measure_value(measure_key, keep, crit2, tuple_k)
            normalizer = (float(len(keep)) / float(n + 1)) if normalised else 1.0
            out.append((base_gap - (m1 - m2)) * normalizer)
        if progress is not None and not progress(i + 1, total):
            break
    return out


# --------------------------------------------------------------------------
# Phase 3 -- the three private sub-steps
# --------------------------------------------------------------------------

def one_shot_topk(scores: list, k: int, epsilon: float, sensitivity: float) -> list:
    """Indices of the k highest-influence predicates, by One-shot Top-k (Section 4.3.1).

    Gumbel noise of scale 2*Delta/eps' added to every score, then the k largest
    noisy scores win.  This is k iterated exponential mechanisms, so setting
    eps' = epsilon/k makes the whole selection epsilon-DP.
    """
    k = max(1, min(int(k), len(scores)))
    if epsilon <= 0 or sensitivity <= 0:
        return list(np.argsort(scores)[::-1][:k])
    eps_each = float(epsilon) / float(k)
    scale = 2.0 * float(sensitivity) / eps_each
    noisy = np.asarray(scores, dtype=float) + np.random.gumbel(loc=0.0, scale=scale, size=len(scores))
    return list(np.argsort(noisy)[::-1][:k])


def influence_intervals(
    true_influences: list,
    chosen: list,
    epsilon: float,
    sensitivity: float,
    gamma: float,
) -> list:
    """Gamma-level CI of Inf(p_u) for each selected predicate (Section 4.3.2).

    One Laplace release per predicate at epsilon/k, so the k of them compose to
    epsilon.  P[|Lap(b)| > t] = exp(-t/b) inverts to a margin of b*ln(1/(1-gamma)).
    """
    k = max(1, len(chosen))
    out: list = []
    if epsilon <= 0 or sensitivity <= 0:
        return [(float(true_influences[i]), float(true_influences[i])) for i in chosen]
    b = float(sensitivity) * k / float(epsilon)
    margin = b * math.log(1.0 / (1.0 - float(gamma)))
    for i in chosen:
        noisy = float(true_influences[i]) + float(np.random.laplace(loc=0.0, scale=b))
        out.append((noisy - margin, noisy + margin))
    return out


# --------------------------------------------------------------------------
# Section 4.4 -- putting it all together
# --------------------------------------------------------------------------

def driver_breakdown(
    df: pd.DataFrame,
    attr: str,
    value: Any,
    outcome: str,
    epsilon: float,
    with_truth: bool = False,
) -> Optional[dict]:
    """The outcome among the rows one predicate selects, against everyone else.

    Phase 3 names a driver; this says what is actually true of it. The driver
    usually sits on a THIRD attribute -- comparing sex against marital-status,
    the rows that carry the gap are relationship = 0 -- so the group-by over the
    compared attributes cannot show it, and nothing else in the app can.

    PRIVACY STATUS. A new release, paid for out of W_DRIVER. Which predicate to
    ask about came from the DP top-k, so conditioning on it is post-processing;
    the two cells here are a fresh query over the data and are not. Count and sum
    go out at epsilon/2 each and the two cells partition the rows, so the whole
    breakdown costs epsilon by parallel composition.
    """
    if df is None or len(df) == 0 or attr not in df.columns or outcome not in df.columns:
        return None
    if float(epsilon) <= 0:
        return None
    vals = pd.to_numeric(df[outcome], errors="coerce")
    if vals.isna().all():
        return None
    lo_v, hi_v = float(np.nanmin(vals)), float(np.nanmax(vals))
    span = max(1e-12, hi_v - lo_v)

    eps_half = float(epsilon) / 2.0
    b_cnt, b_sum = 1.0 / eps_half, span / eps_half
    arr = vals.to_numpy()
    mask = (df[attr] == value).to_numpy()

    out: dict = {
        "attribute": attr,
        "value": str(value),
        "outcome": outcome,
        "isRate": abs(lo_v) < 1e-9 and abs(hi_v - 1.0) < 1e-9,
        "epsilon": float(epsilon),
    }
    for key, m in (("inside", mask), ("outside", ~mask)):
        n = float(m.sum())
        total = float(np.nansum(arr[m]))
        n_hat = n + float(np.random.laplace(0.0, b_cnt))
        s_hat = total + float(np.random.laplace(0.0, b_sum))
        denom = max(1.0, n_hat)
        cell = {"count": max(0.0, n_hat), "mean": s_hat / denom, "noise": b_sum / denom}
        if with_truth:
            cell["trueMean"] = (total / n) if n > 0 else 0.0
            cell["trueCount"] = n
        out[key] = cell
    return out


# How a share of the gap is said in words. Deliberately coarse: the reader was
# shown a two-ended interval once and found it unreadable, and a point estimate
# would be a lie about a noisy release.
_MAGNITUDE_BANDS = (
    (0.15, "a small part"),
    (0.35, "about a quarter"),
    (0.65, "about half"),
    (0.85, "most"),
    (float("inf"), "almost all"),
)


_CODEBOOKS: Optional[list] = None


def codebook_for(df: Optional[pd.DataFrame]) -> Optional[dict]:
    """The public codebook whose columns all appear in `df`, if any."""
    global _CODEBOOKS
    if df is None:
        return None
    if _CODEBOOKS is None:
        _CODEBOOKS = []
        if _CODEBOOK_DIR.is_dir():
            for f in sorted(_CODEBOOK_DIR.glob("*.json")):
                try:
                    _CODEBOOKS.append(json.loads(f.read_text()))
                except Exception:  # pragma: no cover - a bad file is skipped, not fatal
                    continue
    cols = set(map(str, df.columns))
    for cb in _CODEBOOKS:
        if set(cb.get("columns", [])) <= cols:
            return cb
    return None


def value_label(cb: Optional[dict], attr: str, value: Any) -> str:
    """`attr = value` with the value decoded through the codebook when there is one."""
    shown = str(value)
    if cb:
        labels = (cb.get("labels") or {}).get(str(attr))
        if labels:
            try:
                i = int(float(value))
                if 0 <= i < len(labels):
                    shown = labels[i]
            except (TypeError, ValueError):
                pass
    return f"{attr} = {shown}"


def _criteria_attrs(crit1: list, crit2: list) -> set:
    attrs: set = set()
    for crit in (crit1 or []) + (crit2 or []):
        for a in crit:
            if a:
                attrs.add(a)
    return attrs


def explain(
    measure_key: str,
    df: pd.DataFrame,
    crit1: list,
    crit2: list,
    value1: float,
    value2: float,
    std1: Optional[float],
    std2: Optional[float],
    epsilon: float,
    k: int = 1,
    gamma: float = 0.95,
    tuple_k: Optional[int] = None,
    progress: Optional[Callable[[int, int], bool]] = None,
    compare_to_truth: bool = False,
    runs: int = 1,
) -> dict:
    """Run the adapted three-phase DPXPlain and return its explanation table.

    `value1`/`value2` are the scores Phase 1 already released (each the mean of
    `runs` independent releases), and `std1`/`std2` the exact standard
    deviations of the Laplace noise on ONE release, which the demo knows in
    closed form.  Phase 2 reuses them for free.

    Phase 3 always runs and always spends `epsilon` (the budget set in the
    configuration), split W_TOPK / W_PART_HI / W_PART_LO / W_COUNT: the selected
    predicate, what its rows add to each set's score (whose difference is its
    influence), and how many rows it holds.
    It ends in status "driver" or "no_driver".

    The larger of the two released scores is taken as group a_i, so the question
    always reads "why is this set's score higher?" the way the user sees it.
    """
    flipped = float(value2) > float(value1)
    hi_label, lo_label = ("Criteria set 1", "Criteria set 2") if not flipped else ("Criteria set 2", "Criteria set 1")
    hi_crit, lo_crit = (crit1, crit2) if not flipped else (crit2, crit1)
    hi_val, lo_val = (float(value1), float(value2)) if not flipped else (float(value2), float(value1))
    hi_std, lo_std = (std1, std2) if not flipped else (std2, std1)
    runs = max(1, int(runs or 1))
    normalised = measure_key in NORMALISED_MEASURES
    w_total = W_TOTAL
    cb = codebook_for(df)

    # A Laplace release of scale b has standard deviation sqrt(2)*b.
    b_hi = (float(hi_std) / math.sqrt(2.0)) if hi_std else 0.0
    b_lo = (float(lo_std) / math.sqrt(2.0)) if lo_std else 0.0

    # ---- Phase 2: is the observed ordering real?  (free -- post-processing) ----
    gap_lo, gap_hi = gap_confidence_interval(hi_val, lo_val, b_hi, b_lo, gamma, runs)
    question_holds = gap_lo > 0.0
    gap_obs = hi_val - lo_val

    out: dict = {
        "measureKey": measure_key,
        "higherLabel": hi_label,
        "lowerLabel": lo_label,
        "higherCriteria": [list(c) for c in hi_crit],
        "lowerCriteria": [list(c) for c in lo_crit],
        "higherValue": hi_val,
        "lowerValue": lo_val,
        "observedGap": gap_obs,
        "gapCI": [gap_lo, gap_hi],
        "gamma": float(gamma),
        "epsilon": float(epsilon),
        "runs": runs,
        "questionHolds": bool(question_holds),
        "rows": [],
        "predicateSpaceSize": 0,
        "k": int(k),
        "normalised": normalised,
        "budgetSplit": {
            "topk": float(epsilon) * W_TOPK / w_total,
            "partHigher": float(epsilon) * W_PART_HI / w_total,
            "partLower": float(epsilon) * W_PART_LO / w_total,
            "rowCount": float(epsilon) * W_COUNT / w_total,
        },
        "epsSpent": 0.0,
        "status": None,
        "aborted": False,
        "compareToTruth": bool(compare_to_truth),
    }
    out["scoreReading"] = _score_reading(measure_key, hi_val, lo_val, hi_crit, lo_crit, df, tuple_k)
    # Each score's 95% range from its known noise (free, post-processing): the
    # explanation shows these instead of only saying "very likely real".
    m_hi, m_lo = _score_margin(b_hi, runs, gamma), _score_margin(b_lo, runs, gamma)
    out["scoreRanges"] = {
        "higher": [max(0.0, hi_val - m_hi), hi_val + m_hi],
        "lower": [max(0.0, lo_val - m_lo), lo_val + m_lo],
    }
    out["rangesReading"] = (
        _ranges_reading(measure_key, out["scoreRanges"]["higher"], out["scoreRanges"]["lower"],
                        hi_crit, lo_crit, df, tuple_k)
        if (m_hi > 0 or m_lo > 0) else None
    )

    def finish(status: str) -> dict:
        out["status"] = status
        out["driverReading"] = _driver_reading(out)
        out["mechanismReading"] = _mechanism_reading(out)
        out["summary"] = summary_paragraph(out)
        out["costLine"] = _cost_line(out)
        return out


    # ---- Phase 3 ----
    predicates = build_predicate_space(df, _criteria_attrs(crit1, crit2))
    out["predicateSpaceSize"] = len(predicates)
    out["duplicatesMerged"] = sum(len(p.aliases) for p in predicates)
    if not predicates:
        out["note"] = (
            "Every attribute in the dataset is named by one of the criteria sets, so there is "
            "no attribute left to build explanation predicates from."
        )
        return finish("no_predicates")

    delta_hi = measure_sensitivity(measure_key, df, hi_crit, tuple_k)
    delta_lo = measure_sensitivity(measure_key, df, lo_crit, tuple_k)
    sensitivity = influence_sensitivity(delta_hi, delta_lo, normalised)
    out["influenceSensitivity"] = sensitivity

    # Noise scales actually in force -- functions of Delta_Inf, k and epsilon only
    # (Delta_Inf depends on the row count and the criteria sizes, both public).
    k_eff = max(1, min(int(k), len(predicates)))
    eps_topk = out["budgetSplit"]["topk"]
    log_g = math.log(1.0 / (1.0 - float(gamma)))
    b_hi_part = influence_sensitivity(delta_hi, 0.0, normalised) * k_eff / out["budgetSplit"]["partHigher"]
    b_lo_part = influence_sensitivity(delta_lo, 0.0, normalised) * k_eff / out["budgetSplit"]["partLower"]
    # The influence is A_hat - B_hat: its margin is the gamma-quantile of the
    # difference of two independent Laplace draws (exact, via _laplace_diff_tail).
    margin = gap_confidence_interval(0.0, 0.0, b_hi_part, b_lo_part, gamma)[1]
    out["noiseScales"] = {
        "topkGumbel": (2.0 * sensitivity * k_eff / eps_topk) if eps_topk > 0 else None,
        "partLaplace": [b_hi_part, b_lo_part],
        "influenceMargin": margin,
    }


    if progress is not None and not progress(0, len(predicates)):
        out["aborted"] = True
        return finish("aborted")

    base_gap = measure_value(measure_key, df, hi_crit, tuple_k) - measure_value(
        measure_key, df, lo_crit, tuple_k
    )
    influences = compute_influences(
        measure_key, df, hi_crit, lo_crit, predicates, base_gap, tuple_k, progress, normalised
    )
    if len(influences) < len(predicates):
        out["aborted"] = True
        return finish("aborted")

    chosen = one_shot_topk(influences, k, eps_topk, sensitivity)
    out["epsSpent"] = float(epsilon)
    m_hi_full = measure_value(measure_key, df, hi_crit, tuple_k)
    m_lo_full = measure_value(measure_key, df, lo_crit, tuple_k)

    # The two parts of each selected predicate's influence, released.
    parts = []
    for idx in chosen:
        p = predicates[idx]
        keep = df[df[p.attr] != p.value]
        norm = (float(len(keep)) / float(len(df) + 1)) if normalised else 1.0
        a_true = (m_hi_full - measure_value(measure_key, keep, hi_crit, tuple_k)) * norm
        b_true = (m_lo_full - measure_value(measure_key, keep, lo_crit, tuple_k)) * norm
        a_hat = a_true + float(np.random.laplace(0.0, b_hi_part))
        b_hat = b_true + float(np.random.laplace(0.0, b_lo_part))
        parts.append((a_true, b_true, a_hat, b_hat))
    inf_cis = [((a_hat - b_hat) - margin, (a_hat - b_hat) + margin) for (_, _, a_hat, b_hat) in parts]

    # Relative influence, for display only (Section 4.4): divided by the *noisy*
    # gap, so post-processing and free.
    denom = abs(gap_obs)
    scale = (1.0 / denom) if denom > 1e-12 else None
    n = len(df)

    rows = []
    for (idx, (ci_lo, ci_hi), (a_true, b_true, a_hat, b_hat)) in zip(chosen, inf_cis, parts):
        p = predicates[idx]
        row = {
            "predicate": p.label,
            "label": value_label(cb, p.attr, p.value),
            "attribute": p.attr,
            "value": str(p.value),
            "aliases": list(p.aliases),
            "influenceCI": [ci_lo, ci_hi],
            "relInfluenceCI": [ci_lo * scale, ci_hi * scale] if scale else None,
            "trueRelInfluence": (influences[idx] * scale) if (compare_to_truth and scale) else None,
        }
        # How many rows the predicate holds: one noisy count (sensitivity 1, paid
        # from W_COUNT). It says how concentrated the gap is ("about 5% of the
        # rows carry half of it"), and for a normalised measure it also undoes
        # the |D_-p|/(|D|+1) scaling so the share of the gap is stated literally.
        eps_cnt = out["budgetSplit"]["rowCount"] / max(1, len(chosen))
        n_p = int((df[p.attr] == p.value).sum())
        n_p_hat = n_p + (float(np.random.laplace(0.0, 1.0 / eps_cnt)) if eps_cnt > 0 else 0.0)
        n_p_hat = min(float(n), max(0.0, n_p_hat))
        row["rowCountReleased"] = n_p_hat
        row["rowShare"] = n_p_hat / float(n) if n else None
        share = row["relInfluenceCI"]
        if share and normalised:
            keep_hat = min(float(n), max(1.0, float(n) - n_p_hat))
            factor = float(n + 1) / keep_hat
            share = [share[0] * factor, share[1] * factor]
            if compare_to_truth and row["trueRelInfluence"] is not None:
                row["trueShare"] = row["trueRelInfluence"] * float(n + 1) / max(1.0, float(n - n_p))
        elif share and compare_to_truth:
            row["trueShare"] = row["trueRelInfluence"]
        row["shareCI"] = share

        # HOW the rows carry the gap: the two released parts, each with its own
        # Laplace margin.
        m_a, m_b = b_hi_part * log_g, b_lo_part * log_g
        row["splitCI"] = {
            "higherSet": [a_hat - m_a, a_hat + m_a],
            "lowerSet": [b_hat - m_b, b_hat + m_b],
        }
        if compare_to_truth:
            row["trueSplit"] = {"higherSet": a_true, "lowerSet": b_true}
        rows.append(row)

    rows.sort(key=lambda r: (-(r["influenceCI"][1]), -(r["influenceCI"][0]), r["predicate"]))
    out["rows"] = rows
    est = [r for r in rows if (r.get("shareCI") or [0, 0])[0] > 0]

    # ---- Admin only: what Phase 3 would have said with no noise at all. ----
    # `influences` holds the exact influence of every candidate, computed before
    # any mechanism touched it, so this costs nothing: no budget, and no work
    # beyond an argmax over a list already in memory. It is NOT a DP release and
    # never leaves the machine (render_report marks it 'Admin check:', which the
    # readability pass strips). It states the noiseless top driver and its share,
    # beside the released figures already on screen, so an admin can see for
    # themselves how far the mechanism landed from the truth.
    if compare_to_truth and influences and scale:
        _admin_true_driver(out, influences, predicates, df, cb, normalised, scale)
    return finish("driver" if est else "no_driver")


def _admin_true_driver(out, influences, predicates, df, cb, normalised, scale) -> None:
    """Admin only: the group that carries most of the gap when no noise is added."""
    arr = np.asarray(influences, dtype=float)
    best = int(np.argmax(arr))
    bp = predicates[best]
    n = len(df)
    true_share = float(arr[best]) * scale
    if normalised:
        n_best = int((df[bp.attr] == bp.value).sum())
        true_share *= float(n + 1) / max(1.0, float(n - n_best))
    out["trueDriver"] = {
        "predicate": bp.label,
        "label": value_label(cb, bp.attr, bp.value),
        "relInfluence": true_share,
    }
    out["trueDriverReading"] = _true_driver_reading(
        {"predicate": out["trueDriver"]["label"], "relInfluence": true_share}
    )


def _pct1(x: float) -> str:
    """A percentage at one decimal, with a bare '.0' dropped: 19.0 -> '19%'.

    One decimal is as fine as these readings get, and printing '19.0%' where
    '19%' will do spends three characters of a sentence that is budgeted in
    words. 10.0 -> '10%', never '1%'.
    """
    s = f"{float(x):.1f}"
    return (s[:-2] if s.endswith(".0") else s) + "%"


MEASURE_TITLES = {
    "mutual_information_baseline": "Mutual Information (baseline)",
    "mi_proxy_tvd": "TVD-based Unfairness",
    "repair_maxsat": "Repair-based Unfairness",
    "tuple_contribution": "Contribution-based Unfairness",
}


def _criteria_phrase(criteria: list) -> str:
    """One criteria set written out by attribute, e.g. "sex vs income>50K"."""
    parts = []
    for c in criteria or []:
        c = list(c)
        if len(c) >= 3 and c[2]:
            parts.append(f"{c[0]} vs {c[1]}, given {c[2]}")
        elif len(c) >= 2:
            parts.append(f"{c[0]} vs {c[1]}")
        elif c:
            parts.append(str(c[0]))
    return "; ".join(parts) if parts else "(not given)"


def _fmt_group_value(v: float, is_rate: bool) -> str:
    return f"{v * 100:.1f}%" if is_rate else f"{v:,.4g}"


def _fmt_noise(v: float, is_rate: bool) -> str:
    """Like _fmt_group_value but keeps small magnitudes legible.

    A noise of 0.0003 printed to one decimal as a percentage is "0.0%", which
    reads as "none" when it means "three hundredths of a point" -- and the whole
    point of printing it is to be compared against the spread.
    """
    if not is_rate:
        return f"{v:,.3g}"
    p = v * 100.0
    if p >= 1:
        return f"{p:.1f}%"
    if p >= 0.01:
        return f"{p:.2g}%"
    return f"{p:.1g}%"


def _score_reading(
    measure_key: str,
    hi_val: float,
    lo_val: float,
    hi_criteria: list,
    lo_criteria: list,
    df: pd.DataFrame,
    tuple_k: Optional[int] = None,
) -> Optional[str]:
    """What the released score MEANS, in the unit the measure actually works in.

    The four measures return four different kinds of number, and until this was
    written the explanation never said which. A reader was told one set scored
    higher than another and shown two group rates -- true of any aggregate query,
    and silent about what the measure had computed.

    All of it is post-processing of scores Phase 1 already released, so it costs
    no further privacy budget. Domain sizes are read off the data and treated as
    public, the same assumption build_predicate_space and driver_breakdown make.
    """
    def attr_of(criteria):
        for c in criteria or []:
            c = list(c)
            if len(c) >= 2:
                return str(c[0]), str(c[1])
        return None

    hi = attr_of(hi_criteria)
    lo = attr_of(lo_criteria)
    if not hi or not lo:
        return None
    (hi_attr, outcome), (lo_attr, _) = hi, lo
    # The condition both sets share, if any ("given complications"). Dropping it
    # turned a conditional statement into an unconditional one.
    cond = _shared_condition(hi_criteria, lo_criteria)
    among = f" given {cond}" if cond else ""

    if measure_key == "repair_maxsat":
        # The score is a raw count of rows that would have to change.
        n = len(df)
        return (
            f"Making {outcome} independent of {hi_attr}{among} requires changing about "
            f"{max(0.0, hi_val):,.0f} of {n:,} rows, compared to {max(0.0, lo_val):,.0f} for "
            f"{lo_attr}."
        )

    if measure_key == "mi_proxy_tvd":
        # The measure returns 2 * TVD**2 (see proxy_mutual_information_tvd), so
        # the total variation distance itself is sqrt(score / 2) -- the share of
        # probability mass that would have to move for the two to be independent.
        def tvd(x):
            return math.sqrt(max(0.0, float(x)) / 2.0)
        return (
            f"Making {outcome} independent of {hi_attr}{among} requires changing about "
            f"{_pct1(tvd(hi_val) * 100)} of its values, compared to {_pct1(tvd(lo_val) * 100)} "
            f"for {lo_attr}."
        )

    if measure_key == "mutual_information_baseline":
        # MI in nats, against the most it could possibly be for these domains:
        # ln(min(|S|, |O|)).
        try:
            cap_hi = math.log(max(2, min(df[hi_attr].nunique(), df[outcome].nunique())))
        except Exception:
            return None
        # As a share of the most MI these domains allow, ln(min(|S|,|O|)).  Not
        # "percent of the uncertainty removed", which would need H(outcome) and a
        # release to compute it; this denominator is a function of domain sizes
        # only, and those are already treated as public.  Reported this way
        # because the raw figure is in nats, a unit the reader has no reason to
        # know -- and whose ceiling here, 0.69, is just ln 2 for a binary
        # outcome, which looks arbitrary on screen and is really the 100% mark.
        def share(x):
            return max(0.0, float(x)) / cap_hi * 100.0
        return (
            f"{hi_attr} carries about {_pct1(share(hi_val))} of the maximum possible information "
            f"about {outcome}{among}, compared to {_pct1(share(lo_val))} for {lo_attr}."
        )

    if measure_key == "tuple_contribution":
        k = int(tuple_k or 200)
        return (
            f"The {k} rows that contribute most to the violation have a combined imbalance of "
            f"{float(hi_val):.4g} for {hi_attr}{among}, compared to {float(lo_val):.4g} for {lo_attr}."
        )

    return None


def _shared_condition(hi_criteria: list, lo_criteria: list) -> Optional[str]:
    """The conditioning attribute both criteria sets use, or None."""
    def cond(criteria):
        for c in criteria or []:
            c = list(c)
            if len(c) >= 3 and c[2]:
                return str(c[2])
        return None
    a, b = cond(hi_criteria), cond(lo_criteria)
    return a if a and a == b else None


def _true_driver_reading(true_driver: dict) -> str:
    """The admin-only line: what the top driver is when no noise is added at all.

    A plain statement of fact, with nothing about what the mechanism did with it.
    It used to branch five ways on whether the selection had found this group,
    missed it, or named another -- which reported on the algorithm rather than on
    the data, and read as an apology. The released side of the comparison is on
    screen beside this line anyway, so an admin can see for themselves whether
    the two agree.
    """
    return (
        f"Without noise, the rows with {_nb(true_driver['predicate'])} explain "
        f"{_pct1(true_driver['relInfluence'] * 100)} of the gap."
    )


def _first_pair(criteria: list) -> Optional[tuple]:
    for c in criteria or []:
        c = list(c)
        if len(c) >= 2:
            return str(c[0]), str(c[1])
    return None


def _rows_phrase(frac: Optional[float]) -> str:
    """'about 5% of the rows', from the released row count."""
    if frac is None:
        return "some of the rows"
    pct = 100.0 * frac
    if pct < 1:
        return "under 1% of the rows"
    if pct > 99:
        return "almost all of the rows"
    return f"about {pct:.0f}% of the rows"


# An en dash between word joiners, and "attr = value" with no-break spaces, so a
# window never wraps a range ("9.9-" / "11.0%") or a predicate ("county =" / "1")
# across two lines.
_RANGE_DASH = "\u2060\u2013\u2060"


def _nb(label: str) -> str:
    return str(label).replace(" = ", "\u00a0=\u00a0")


def _score_margin(b: float, runs: int, gamma: float) -> float:
    """Gamma-quantile of |noise| on ONE displayed score (the mean of `runs` Laplace(b) draws)."""
    if b <= 0:
        return 0.0
    if int(runs) > 1:
        return _mean_noise_margin(b, 0.0, int(runs), gamma)
    return b * math.log(1.0 / (1.0 - float(gamma)))


def _ranges_reading(
    measure_key: str,
    hi_rng: tuple,
    lo_rng: tuple,
    hi_criteria: list,
    lo_criteria: list,
    df: pd.DataFrame,
    tuple_k: Optional[int] = None,
) -> Optional[str]:
    """Each set's score as the range the privacy noise leaves it in, in the measure's unit.

    The same reading as _score_reading, but with both ends of each score's
    gamma-range instead of the point value: this is what "very likely real"
    rests on, so the reader can see it instead of being told it. Post-processing
    of the Phase-1 release and its known noise, so free.
    """
    hi, lo = _first_pair(hi_criteria), _first_pair(lo_criteria)
    if not hi or not lo:
        return None
    (hi_attr, outcome), (lo_attr, _) = hi, lo
    cond = _shared_condition(hi_criteria, lo_criteria)
    # The condition is stated once, in the conclusion that opens the paragraph.
    collapsed = []

    def span(a: str, b: str, unit: str = "") -> str:
        collapsed.append(a == b)
        return f"{a}{unit}" if a == b else f"{a}{_RANGE_DASH}{b}{unit}"

    def tail() -> str:
        # The confidence level closes the sentence. When the noise is too small
        # to show at the printed precision there are no ranges, only values.
        return "." if all(collapsed) else ", with 95% confidence."

    if measure_key == "repair_maxsat":
        n = len(df)
        r = lambda x: span(f"{math.floor(max(0.0, x[0])):,.0f}", f"{math.ceil(max(0.0, x[1])):,.0f}")
        hi_s, lo_s = r(hi_rng), r(lo_rng)
        return (f"Making {outcome} independent of {hi_attr} requires changing "
                f"{hi_s} of {n:,} rows, compared to {lo_s} for {lo_attr}{tail()}")
    if measure_key == "mi_proxy_tvd":
        t = lambda v: math.sqrt(max(0.0, float(v)) / 2.0) * 100.0
        r = lambda x: span(f"{t(x[0]):.1f}", f"{t(x[1]):.1f}", "%")
        hi_s, lo_s = r(hi_rng), r(lo_rng)
        return (f"Making {outcome} independent of {hi_attr} requires changing "
                f"{hi_s} of its values, compared to {lo_s} for {lo_attr}{tail()}")
    if measure_key == "mutual_information_baseline":
        try:
            cap = math.log(max(2, min(df[hi_attr].nunique(), df[outcome].nunique())))
        except Exception:
            return None
        s = lambda v: max(0.0, float(v)) / cap * 100.0
        r = lambda x: span(f"{s(x[0]):.1f}", f"{s(x[1]):.1f}", "%")
        hi_s, lo_s = r(hi_rng), r(lo_rng)
        return (f"The attribute {hi_attr} carries {hi_s} of the maximum possible information "
                f"about {outcome}, compared to {lo_s} for {lo_attr}{tail()}")
    if measure_key == "tuple_contribution":
        k = int(tuple_k) if tuple_k else 200
        r = lambda x: span(f"{max(0.0, x[0]):.4g}", f"{max(0.0, x[1]):.4g}")
        hi_s, lo_s = r(hi_rng), r(lo_rng)
        return (f"The {k} rows that contribute most to the violation have a combined "
                f"imbalance of {hi_s} for {hi_attr}, compared to {lo_s} for {lo_attr}{tail()}")
    return None


def _meaning_reading(res: dict) -> str:
    """What the two ranges mean for the comparison -- the Phase-2 verdict, explained."""
    rh, rl = res.get("scoreRanges", {}).get("higher"), res.get("scoreRanges", {}).get("lower")
    overlap = bool(rh and rl and rh[0] <= rl[1])
    if "with 95% confidence" not in (res.get("rangesReading") or ""):
        # No visible ranges (the noise is below the printed precision): the
        # conclusion already says what the comparison shows.
        return ""
    if not res.get("questionHolds"):
        return "These ranges overlap."
    if overlap:
        return "These ranges overlap slightly, but the gap is still larger than the privacy noise."
    return "These ranges do not overlap."


def _share_span(lo: float, hi: float) -> str:
    """A share-of-the-gap interval in words: '40-80%', 'at least 40%', 'all'."""
    a = max(0, int(math.floor(lo * 20)) * 5)
    if lo >= 0.95:
        return "all"
    if hi >= 1.0:
        return f"at least {a}%"
    b = min(100, int(math.ceil(hi * 20)) * 5)
    return f"about {a}%" if a == b else f"{a}{_RANGE_DASH}{b}%"


def _data_pct(frac: Optional[float]) -> str:
    if frac is None:
        return "part"
    pct = 100.0 * frac
    return "under 1%" if pct < 1 else f"{pct:.0f}%"


def _driver_reading(res: dict) -> str:
    """WHERE the difference comes from: the selected group, its size and its share.

    Composed here rather than left to a language model: the branch conditions
    are statistical, and a model asked to pick between them picks wrong often
    enough to matter.
    """
    if res.get("status") in ("no_predicates", "aborted") or not res.get("rows"):
        return ""
    rows = res["rows"]
    est = [r for r in rows if (r.get("shareCI") or [0, 0])[0] > 0]
    if not res.get("questionHolds"):
        # The gap itself could be zero, so "a share of the gap" has no meaning:
        # 80% of a gap that may not exist is not a finding. What the release can
        # still support is the direction a group's rows push the two scores,
        # which does not depend on the gap being real.
        top = (est or rows)[0]
        sh = top.get("shareCI") or [0, 0]
        size = f"{_data_pct(top.get('rowShare'))} of the data"
        if est:
            return (f"The rows with {_nb(top['label'])} ({size}) increase the difference, "
                    f"and removing them would reduce it.")
        if sh[1] < 0:
            return (f"The rows with {_nb(top['label'])} ({size}) reduce the difference, "
                    f"and removing them would increase it.")
        return "No group of rows explains a significant share of the difference."
    if not est:
        top = rows[0]
        sh = top.get("shareCI") or [0, 0]
        if sh[1] < 0:
            # Entirely below zero: those rows demonstrably narrow the gap.
            return (
                f"Removing the rows with {_nb(top['label'])} ({_data_pct(top.get('rowShare'))} of "
                f"the data) would widen the gap by {_share_span(-sh[1], -sh[0])}."
            )
        # Straddles zero: name no group the release does not support (a name is
        # what the reader would remember).
        return "No group of rows explains a significant share of the gap."

    top = est[0]
    lo, hi = top["shareCI"]
    frac = top.get("rowShare")
    return (
        f"Removing the rows with {_nb(top['label'])} ({_data_pct(frac)} of the data) would "
        f"close {_share_span(lo, hi)} of the gap."
    )


def _mechanism_reading(res: dict) -> str:
    """HOW the named rows carry the difference: which set's disparity they move.

    Only said when the released split is clear of zero; otherwise nothing.
    """
    rows = res.get("rows") or []
    est = [r for r in rows if (r.get("shareCI") or [0, 0])[0] > 0]
    if not est or not est[0].get("splitCI"):
        return ""
    hi_p, lo_p = _first_pair(res.get("higherCriteria")), _first_pair(res.get("lowerCriteria"))
    if not hi_p or not lo_p or hi_p[0] == lo_p[0]:
        return ""
    hi_attr, lo_attr = hi_p[0], lo_p[0]
    a, b = est[0]["splitCI"]["higherSet"], est[0]["splitCI"]["lowerSet"]
    a_up, a_down = a[0] > 0, a[1] < 0
    b_up, b_down = b[0] > 0, b[1] < 0
    if a_up and b_down:
        return (f"These rows increase the disparity across {hi_attr} and reduce it across "
                f"{lo_attr}.")
    if b_down:
        return f"These rows reduce the disparity across {lo_attr}."
    if a_up and b_up:
        return f"These rows increase the disparity across both, more across {hi_attr}."
    if a_up:
        return f"These rows increase the disparity across {hi_attr}."
    if a_down:
        return f"These rows reduce the disparity across {hi_attr}, and more across {lo_attr}."
    return ""


def _band_word(x: float) -> str:
    for edge, word in _MAGNITUDE_BANDS:
        if max(0.0, float(x)) <= edge:
            return word
    return _MAGNITUDE_BANDS[-1][1]


def _plain_reading(hi_criteria: list, lo_criteria: list) -> Optional[str]:
    """The comparison in the words the reader thinks in, with its direction fixed."""
    hi, lo = _first_pair(hi_criteria), _first_pair(lo_criteria)
    if not hi or not lo:
        return None
    (hi_attr, outcome), (lo_attr, _) = hi, lo
    if hi_attr == lo_attr:
        return None
    cond = _shared_condition(hi_criteria, lo_criteria)
    among = f" given {cond}" if cond else ""
    return f"There is more disparity in {outcome} across {hi_attr} than across {lo_attr}{among}."


def _conclusion(res: dict) -> str:
    """The opening sentence: which way the comparison goes, and whether it holds.

    Stated first so the reader gets the verdict before the figures behind it.
    When the gap may be noise, the direction is attributed to the released
    scores rather than to the data.
    """
    holds = bool(res.get("questionHolds"))
    hi_c, lo_c = res.get("higherCriteria"), res.get("lowerCriteria")
    hi, lo = _first_pair(hi_c), _first_pair(lo_c)
    if hi and lo and hi[0] != lo[0]:
        (hi_attr, outcome), (lo_attr, _) = hi, lo
        cond = _shared_condition(hi_c, lo_c)
        among = f" given {cond}" if cond else ""
        comparison = f"more disparity in {outcome} across {hi_attr} than across {lo_attr}{among}"
        if holds:
            return f"There is {comparison}, and the gap is not caused by the privacy noise."
        return f"The released scores show {comparison}, but the gap may be caused by the privacy noise."
    hl, ll = res.get("higherLabel", "One criteria set"), res.get("lowerLabel", "the other")
    if holds:
        return f"{hl} shows more unfairness than {ll}, and the gap is not caused by the privacy noise."
    return f"{hl} scores higher than {ll}, but the gap may be caused by the privacy noise."


def summary_paragraph(res: dict) -> str:
    """The explanation, conclusion first, built on DPXPlain's intervals:

    1. the conclusion: which way the comparison goes and whether the gap holds
       against the privacy noise (Phase 2);
    2. the evidence: each set's score as a 95% range in the measure's unit, and
       whether the two ranges overlap;
    3. where it comes from: the share of the gap the group's rows would close, or
       that no group explains a significant share (Phase 3);
    4. how those rows carry it (Phase 3), when that is clear;
    then, in Admin mode, the top driver as it stands with no noise added.
    """
    parts = [_conclusion(res)]
    if res.get("rangesReading"):
        ranges, evidence = res["rangesReading"], _meaning_reading(res)
        if evidence and ranges.endswith("."):
            # One sentence: the figures, then what the ranges show.
            ranges = f"{ranges[:-1]}, and {evidence[:1].lower()}{evidence[1:]}"
        parts.append(ranges)
    elif res.get("scoreReading"):
        parts.append(res["scoreReading"])
    driver = res.get("driverReading") or _driver_reading(res)
    if driver and res.get("questionHolds") and driver.startswith("No group of rows"):
        # The gap is real, but nothing in the data accounts for it: a contrast.
        driver = "However, n" + driver[1:]
    for line in (driver, res.get("mechanismReading")):
        if line:
            parts.append(line)
    if res.get("note"):
        parts.append(res["note"])
    if res.get("compareToTruth") and res.get("trueDriverReading"):
        parts.append(res["trueDriverReading"])
    return " ".join(parts)


def _cost_line(res: dict) -> str:
    """What the explanation spent, without writing the budget out (report only)."""
    if float(res.get("epsSpent") or 0.0) <= 0:
        return "This explanation spent no privacy budget."
    return "This explanation spent the privacy budget set in the configuration."


def _pct(x: Optional[float]) -> str:
    if x is None:
        return "n/a"
    return f"{x * 100:,.1f}%"


def verdict(res: dict) -> dict:
    """The two conclusions, in plain words, before any of the workings."""
    rows = res.get("rows") or []
    est = [r for r in rows if (r.get("shareCI") or [0, 0])[0] > 0]
    neg = [r for r in rows if (r.get("shareCI") or [0, 0])[1] < 0]
    out = {
        "gapHolds": bool(res.get("questionHolds")),
        "establishedCount": len(est),
        "dampingCount": len(neg),
        "candidateCount": len(rows),
        "status": res.get("status"),
    }
    out["gapLine"] = (
        "The difference is significant at 95% confidence."
        if out["gapHolds"] else
        "The difference may be caused by the privacy noise."
    )
    if res.get("note"):
        out["causeLine"] = res["note"]
    elif res.get("status") == "aborted":
        out["causeLine"] = "Stopped before the scoring finished, so no cause was released."
    else:
        out["causeLine"] = res.get("driverReading") or _driver_reading(res)
    return out


def render_report(res: dict) -> str:
    """The explanation as plain text: the summary's parts, then the workings.

    This is what the optional readability pass is given. Everything in it is a DP
    release or a public parameter, except lines that start with 'Admin check:'
    or contain 'true value', which exist only in Admin mode and are removed
    before the text leaves the machine (gemini_integration.strip_non_private).
    """
    title = MEASURE_TITLES.get(res.get("measureKey"), res.get("measureKey", "the measure"))
    gamma_pct = f"{res['gamma'] * 100:g}%"
    g_lo, g_hi = res["gapCI"]
    v = verdict(res)
    L: list = [f"{title}: what explains the gap?", ""]

    hi_c, lo_c = res.get("higherCriteria"), res.get("lowerCriteria")
    if hi_c or lo_c:
        L.append("WHAT WAS COMPARED")
        L.append(f"{_criteria_phrase(hi_c)} scored higher than {_criteria_phrase(lo_c)}.")
        reading = _plain_reading(hi_c, lo_c)
        if reading:
            L.append(f"In plain words: {reading}")
    if res.get("rangesReading"):
        L.append(f"RANGES: {res['rangesReading']} {_meaning_reading(res)}")
    drv = res.get("driverReading")
    if drv:
        # Admin brackets live only in the local summary; the labelled line stays DP-only.
        L.append("DRIVER: " + re.sub(r" \(true [^)]*\)", "", drv))
    if res.get("mechanismReading"):
        L.append(f"HOW: {res['mechanismReading']}")
    if res.get("scoreReading"):
        L.append(f"SCORE READING: {res['scoreReading']}")
    if res.get("trueDriverReading"):
        L.append(f"Admin check: {res['trueDriverReading']} That is NOT a DP release.")
    L.append("")

    L.append("VERDICT")
    L.append(f"1. {v['gapLine']}")
    if (v.get("causeLine") or "").strip():
        L.append(f"2. {v['causeLine']}")
    L.append("")
    L.append("HOW FAR TO TRUST THE ORDERING")
    runs = int(res.get("runs") or 1)
    L.append(
        f"The {gamma_pct} interval for the true gap is [{g_lo:.4g}, {g_hi:.4g}] "
        f"(each score is the mean of {runs} release{'s' if runs != 1 else ''}), "
        + ("entirely above zero." if res["questionHolds"] else
           "and it includes zero -- the noise alone could have produced what you see.")
    )
    L.append("")

    # Only groups the release actually established. A row whose interval straddles
    # zero is left out entirely rather than listed with a caveat: this text is the
    # writer's only input, and a named group on the page is a named group it may
    # reach for, whatever the caveat beside it says.
    shown = [r for r in (res.get("rows") or [])
             if (r.get("shareCI") or [0, 0])[0] > 0 or (r.get("shareCI") or [0, 0])[1] < 0]
    if shown:
        L.append("WHAT EXPLAINS IT")
        if res.get("questionHolds"):
            L.append(
                f"Every candidate group was scored. The share of the gap is given as a "
                f"{gamma_pct} interval."
            )
        else:
            L.append(
                "Every candidate group was scored. No share of the gap is given: the gap "
                "itself could be zero, so a share of it would mean nothing."
            )
        for i, r in enumerate(shown, 1):
            sh = r.get("shareCI") if res.get("questionHolds") else None
            sh_s = f"[{_pct(sh[0])}, {_pct(sh[1])}]" if sh else "not stated"
            tru = r.get("trueShare")
            true_s = f", true value {_pct(tru)}" if tru is not None else ""
            L.append(f"{i}. {r['label']}: share of the gap {sh_s}{true_s}")
    return "\n".join(L)
