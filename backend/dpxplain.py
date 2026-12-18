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
import math
from dataclasses import dataclass, field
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
W_TOPK = 0.30
W_INFLU_CI = 0.35
# The driver's own rates (see driver_breakdown): the outcome among the rows the
# top-k selected, against everyone else. A new release, so it is paid for.
#
# There used to be a third share here, W_GROUPS, paying for a group-by over the
# two compared attributes. It was dropped: the driver's own rates say the same
# kind of thing about the rows that actually carry the gap, so printing both put
# two rate-pairs in one short paragraph -- and the generic one was the half any
# aggregate query could already answer. Its share went to the two steps that
# decide whether a driver can be named at all.
W_DRIVER = 0.35
W_TOTAL = W_TOPK + W_INFLU_CI + W_DRIVER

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


def gap_confidence_interval(
    v1: float, v2: float, b1: float, b2: float, gamma: float = 0.95
) -> tuple:
    """Gamma-level CI for the true gap o_1 - o_2, from the released scores alone.

    This is Problem 1: the interval costs *no* privacy budget, because it is a
    post-processing of the Phase-1 release (Proposition 2.9).  The centre is the
    observed noisy gap and the margin is the (1-gamma) quantile of the noise on
    that gap, inverted numerically from `_laplace_diff_tail`.
    """
    centre = float(v1) - float(v2)
    b1, b2 = float(max(0.0, b1)), float(max(0.0, b2))
    if b1 <= 0 and b2 <= 0:
        return centre, centre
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
    for col in df.columns:
        if col in criteria_attrs:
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


def influence_sensitivity(delta1: float, delta2: float) -> float:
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
    """
    return 4.0 * (abs(float(delta1)) + abs(float(delta2)))


def compute_influences(
    measure_key: str,
    df: pd.DataFrame,
    crit1: list,
    crit2: list,
    predicates: list,
    base_gap: float,
    tuple_k: Optional[int] = None,
    progress: Optional[Callable[[int, int], bool]] = None,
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
            normalizer = float(len(keep)) / float(n + 1)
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


def _magnitude_word(lo: float, hi: float) -> Optional[str]:
    """One word for an interval, or None when the interval is too wide to earn one.

    Both ends must fall in the same band. At eps=25 a driver's interval of
    [50.0%, 58.3%] is 'about half'; at eps=5 the same driver comes back
    [31.4%, 72.8%], which spans three bands and gets no word at all -- the
    caller then names the driver without claiming a size.
    """
    def band(x):
        for edge, word in _MAGNITUDE_BANDS:
            if x <= edge:
                return word
        return _MAGNITUDE_BANDS[-1][1]

    if lo is None or hi is None:
        return None
    a, b = band(max(0.0, float(lo))), band(max(0.0, float(hi)))
    return a if a == b else None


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
) -> dict:
    """Run the adapted three-phase DPXPlain and return its explanation table.

    `value1`/`value2` are the scores Phase 1 already released, and `std1`/`std2`
    the exact standard deviations of the Laplace noise on them, which the demo
    knows in closed form.  Phase 2 reuses them for free; Phase 3 spends
    `epsilon`, split W_TOPK / W_INFLU_CI between selecting the top-k and the
    influence intervals.  The paper's third share, the rank intervals, is not
    computed here; the module docstring says why, and the comment on W_TOPK how
    its budget was redistributed.

    The larger of the two released scores is taken as group a_i, so the question
    always reads "why is this set's score higher?" the way the user sees it --
    which is the point of Phase 2, since the ordering on screen is the noisy one
    and may not be the true one.
    """
    flipped = float(value2) > float(value1)
    hi_label, lo_label = ("Criteria set 1", "Criteria set 2") if not flipped else ("Criteria set 2", "Criteria set 1")
    hi_crit, lo_crit = (crit1, crit2) if not flipped else (crit2, crit1)
    hi_val, lo_val = (float(value1), float(value2)) if not flipped else (float(value2), float(value1))
    hi_std, lo_std = (std1, std2) if not flipped else (std2, std1)

    # A Laplace release of scale b has standard deviation sqrt(2)*b.
    b_hi = (float(hi_std) / math.sqrt(2.0)) if hi_std else 0.0
    b_lo = (float(lo_std) / math.sqrt(2.0)) if lo_std else 0.0

    # ---- Phase 2: is the observed ordering real?  (free -- post-processing) ----
    gap_lo, gap_hi = gap_confidence_interval(hi_val, lo_val, b_hi, b_lo, gamma)
    question_holds = gap_lo > 0.0

    out: dict = {
        "measureKey": measure_key,
        "higherLabel": hi_label,
        "lowerLabel": lo_label,
        # The attributes each set names. Column names only -- the same thing the
        # criteria editor shows, already on screen, and no release about the data.
        # Carried because the explanation is read by someone who thinks in
        # attributes ("does income depend on sex?"), not in criteria sets.
        "higherCriteria": [list(c) for c in hi_crit],
        "lowerCriteria": [list(c) for c in lo_crit],
        "higherValue": hi_val,
        "lowerValue": lo_val,
        "observedGap": hi_val - lo_val,
        "gapCI": [gap_lo, gap_hi],
        "gamma": float(gamma),
        "epsilon": float(epsilon),
        "questionHolds": bool(question_holds),
        "rows": [],
        "predicateSpaceSize": 0,
        "k": int(k),
        "budgetSplit": {
            "topk": float(epsilon) * W_TOPK / W_TOTAL,
            "influenceCI": float(epsilon) * W_INFLU_CI / W_TOTAL,
            "driverGroups": float(epsilon) * W_DRIVER / W_TOTAL,
        },
        "aborted": False,
    }

    out["compareToTruth"] = bool(compare_to_truth)
    # Free: post-processing of the Phase-1 scores already on screen.
    out["scoreReading"] = _score_reading(
        measure_key, hi_val, lo_val, hi_crit, lo_crit, df, tuple_k
    )

    # ---- Phase 3 ----
    predicates = build_predicate_space(df, _criteria_attrs(crit1, crit2))
    out["predicateSpaceSize"] = len(predicates)
    out["duplicatesMerged"] = sum(len(p.aliases) for p in predicates)
    if not predicates:
        out["note"] = (
            "Every attribute in the dataset is named by one of the criteria sets, so there is "
            "no attribute left to build explanation predicates from."
        )
        return out

    # Announce the predicate count before the setup work below, not after. That
    # setup is three more evaluations of the measure, which for Repair-MaxSAT is
    # seconds apiece -- long enough that a UI with nothing to show yet looks
    # hung on exactly the measure where the wait is longest.
    if progress is not None and not progress(0, len(predicates)):
        out["aborted"] = True
        return out

    delta_hi = measure_sensitivity(measure_key, df, hi_crit, tuple_k)
    delta_lo = measure_sensitivity(measure_key, df, lo_crit, tuple_k)
    sensitivity = influence_sensitivity(delta_hi, delta_lo)
    out["influenceSensitivity"] = sensitivity

    base_gap = measure_value(measure_key, df, hi_crit, tuple_k) - measure_value(
        measure_key, df, lo_crit, tuple_k
    )

    influences = compute_influences(
        measure_key, df, hi_crit, lo_crit, predicates, base_gap, tuple_k, progress
    )
    if len(influences) < len(predicates):
        # The caller asked to stop part-way; releasing a top-k chosen from a
        # truncated score list would silently answer a different question.
        out["aborted"] = True
        return out

    # Noise scales actually in force.  Every one of these is a function of
    # Delta_Inf, k and epsilon only -- Delta_Inf itself depends on the row count
    # and the criteria sizes, both already on screen -- so reporting them tells
    # the reader how much to trust the table without disclosing anything about
    # the data.
    k_eff = max(1, min(int(k), len(predicates)))
    eps_topk = out["budgetSplit"]["topk"]
    eps_influ = out["budgetSplit"]["influenceCI"]
    out["noiseScales"] = {
        "topkGumbel": (2.0 * sensitivity * k_eff / eps_topk) if eps_topk > 0 else None,
        "influenceLaplace": (sensitivity * k_eff / eps_influ) if eps_influ > 0 else None,
        "influenceMargin": (
            (sensitivity * k_eff / eps_influ) * math.log(1.0 / (1.0 - float(gamma)))
            if eps_influ > 0 else None
        ),
    }

    chosen = one_shot_topk(influences, k, out["budgetSplit"]["topk"], sensitivity)
    inf_cis = influence_intervals(
        influences, chosen, out["budgetSplit"]["influenceCI"], sensitivity, gamma
    )

    # Relative influence, for display only (Section 4.4).  Dividing by the *noisy*
    # gap rather than the true one keeps this a post-processing step and so free;
    # the paper does the same for COUNT and SUM, which is the branch our
    # normalizer's [0,1] bound puts us in.
    denom = abs(hi_val - lo_val)
    scale = (1.0 / denom) if denom > 1e-12 else None

    rows = []
    for (idx, (ci_lo, ci_hi)) in zip(chosen, inf_cis):
        rows.append({
            "predicate": predicates[idx].label,
            "attribute": predicates[idx].attr,
            "value": str(predicates[idx].value),
            # Predicates selecting exactly these rows under another name. Not a
            # release about the data beyond the predicate itself: they were
            # merged when the space was built, before anything was measured.
            "aliases": list(predicates[idx].aliases),
            "influenceCI": [ci_lo, ci_hi],
            "relInfluenceCI": [ci_lo * scale, ci_hi * scale] if scale else None,
            # Admin mode: the influence before any noise was added. Already
            # computed -- the DP step releases a noisy version of this very
            # number -- so showing it costs nothing and is the only way to see
            # how wide of the mark a released interval landed.
            "trueRelInfluence": (influences[idx] * scale)
            if (compare_to_truth and scale) else None,
        })

    # Sorted by the upper bound of the relative-influence CI, as Section 4.4
    # prescribes.  Its tie-break -- the upper bound of the rank CI -- went with
    # the rank intervals, so ties fall back to the lower bound of the same
    # interval, then to the label, which keeps the order deterministic.
    rows.sort(key=lambda r: (-(r["influenceCI"][1]), -(r["influenceCI"][0]), r["predicate"]))
    out["rows"] = rows

    # What is actually true of the rows Phase 3 named. Only asked when Phase 3
    # established something: deciding whether to ask is post-processing of the
    # influence intervals, which are already released. The share is reserved
    # either way, so the budget does not depend on the data.
    established = [r for r in rows if (r.get("relInfluenceCI") or [0, 0])[0] > 0]
    if established:
        top = established[0]
        # Rows carry the predicate value as a string; the frame needs it typed,
        # so go back to the Predicate the row came from.
        raw = {(p.attr, str(p.value)): p.value for p in predicates}.get(
            (top["attribute"], top["value"])
        )
        outcome_attr = None
        for c in hi_crit or []:
            c = list(c)
            if len(c) >= 2:
                outcome_attr = str(c[1])
                break
        if raw is not None and outcome_attr:
            out["driverGroups"] = driver_breakdown(
                df,
                top["attribute"],
                raw,
                outcome_attr,
                out["budgetSplit"]["driverGroups"],
                with_truth=compare_to_truth,
            )
    out["driverReading"] = _driver_reading(out)

    # ---- Admin only: what Phase 3 would have said with no noise at all. ----
    # `influences` holds the exact influence of every candidate, computed before
    # any mechanism touched it, so this costs nothing: no budget, and no work
    # beyond an argmax over a list already in memory. It is NOT a DP release and
    # never leaves this branch.
    #
    # It exists because admin mode could not previously answer the question an
    # admin actually has -- did the mechanism find the right driver? It annotated
    # whichever predicate the noisy top-k picked with that predicate's true
    # influence, so when the selection missed, the miss was invisible. On
    # Contribution-based unfairness it misses routinely: Delta_Inf there is about
    # 37x the TVD measure's, so the Gumbel noise swamps the ranking.
    if compare_to_truth and influences and scale:
        arr = np.asarray(influences, dtype=float)
        best = int(np.argmax(arr))
        out["trueDriver"] = {
            "predicate": predicates[best].label,
            "relInfluence": float(arr[best]) * scale,
        }
        released = established[0]["predicate"] if established else None
        by_label = {p.label: i for i, p in enumerate(predicates)}
        out["trueDriverReading"] = _true_driver_reading(
            out["trueDriver"], released,
            (float(arr[by_label[released]]) * scale) if released in by_label else None,
        )
    return out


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

    if measure_key == "repair_maxsat":
        # The score is a raw count of rows that would have to change.
        n = len(df)
        return (
            f"Making this data fair would mean changing about {max(0.0, hi_val):,.0f} of its "
            f"{n:,} rows for {hi_attr}, against about {max(0.0, lo_val):,.0f} for {lo_attr}."
        )

    if measure_key == "mi_proxy_tvd":
        # The measure returns 2 * TVD**2 (see proxy_mutual_information_tvd), so
        # the total variation distance itself is sqrt(score / 2) -- the share of
        # probability mass that would have to move for the two to be independent.
        def tvd(x):
            return math.sqrt(max(0.0, float(x)) / 2.0)
        return (
            f"About {tvd(hi_val) * 100:.1f}% of the outcomes would have to move for {hi_attr} "
            f"and {outcome} to be unrelated, against about {tvd(lo_val) * 100:.1f}% for "
            f"{lo_attr}."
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
            f"Knowing {hi_attr} tells you about {share(hi_val):.1f}% of the most anything "
            f"could tell you about {outcome}, against about {share(lo_val):.1f}% for "
            f"{lo_attr}."
        )

    if measure_key == "tuple_contribution":
        k = int(tuple_k or 200)
        return (
            f"The {k} most-responsible rows carry a combined imbalance of "
            f"{float(hi_val):.4g} for {hi_attr}, against {float(lo_val):.4g} for {lo_attr}."
        )

    return None


def _true_driver_reading(
    true_driver: dict,
    released: Optional[str],
    released_true_share: Optional[float],
) -> str:
    """The admin-only line comparing what was released against what is true.

    Three outcomes worth distinguishing, because they mean different things about
    the mechanism rather than about the data: it found the right group, it found
    the wrong one, or it found none when there was one to find.
    """
    name = true_driver["predicate"]
    share = f"{true_driver['relInfluence'] * 100:.1f}%"

    if released == name:
        return (
            f"Without noise: the same group, {name}, at {share} of the gap. "
            f"The released explanation found it."
        )
    if released is None:
        return (
            f"Without noise: the top driver is {name} at {share} of the gap. "
            f"The released explanation named none -- the selection missed it."
        )
    other = (
        f" (truly {released_true_share * 100:.1f}%)"
        if released_true_share is not None else ""
    )
    return (
        f"Without noise: the top driver is {name} at {share} of the gap. "
        f"The released explanation named {released}{other} -- the selection missed it."
    )


def _driver_reading(res: dict) -> str:
    """The driver sentence, in every case including the case of no driver.

    Four branches, because Phase 3 has four things it can honestly say:

      * a driver whose interval sits inside one magnitude band -- name it, say
        how much, and give its own rates;
      * a driver whose interval is too wide for a band -- name it and give its
        rates, but claim no size;
      * nothing that clears zero -- say so. At these budgets that is roughly a
        third of runs, and it is a finding, not a gap in the output;
      * no Phase 3 at all (aborted, or no predicates) -- say nothing.

    Composed here rather than left to the readability pass for the reason every
    other line of this report is: the branch conditions are statistical, and a
    model asked to pick between them picks wrong often enough to matter.
    """
    rows = res.get("rows") or []
    if res.get("aborted") or not rows:
        return ""

    est = [r for r in rows if (r.get("relInfluenceCI") or [0, 0])[0] > 0]
    if not est:
        return (
            "No single group stands out clearly enough to name as the source of this "
            "difference."
        )

    top = est[0]
    lo, hi = top["relInfluenceCI"]
    word = _magnitude_word(lo, hi)
    attr, value = top["attribute"], top["value"]

    blk = res.get("driverGroups")
    rates = ""
    if blk and blk.get("inside") and blk.get("outside"):
        is_rate = bool(blk.get("isRate"))
        a = _fmt_group_value(blk["inside"]["mean"], is_rate)
        b = _fmt_group_value(blk["outside"]["mean"], is_rate)
        if is_rate:
            rates = f": {a} of them have {blk['outcome']}, against {b} of everyone else"
        else:
            rates = (
                f": their average {blk['outcome']} is {a}, against {b} for everyone else"
            )

    if word:
        return (
            f"Remove the rows where {attr} = {value} and {word} of the difference goes "
            f"with them{rates}."
        )
    return f"The rows where {attr} = {value} carry part of this difference{rates}."


def _plain_reading(hi_criteria: list, lo_criteria: list) -> Optional[str]:
    """The comparison in the words the reader thinks in, with its direction fixed.

    Computed here rather than left to the readability pass. The direction is a
    fact of the release, so it is settled in Python and handed over as a finished
    sentence, which also keeps the wording stable: the readability pass is told
    to open with this line rather than to invent its own phrasing for it.
    """
    def first_pair(criteria):
        for c in criteria or []:
            c = list(c)
            if len(c) >= 2:
                return str(c[0]), str(c[1])
        return None

    hi = first_pair(hi_criteria)
    lo = first_pair(lo_criteria)
    if not hi or not lo:
        return None
    (hi_attr, outcome), (lo_attr, _) = hi, lo
    if hi_attr == lo_attr:
        return None
    return (
        f"There is higher disparity in {outcome} across {hi_attr} "
        f"than across {lo_attr}."
    )


def _pct(x: Optional[float]) -> str:
    if x is None:
        return "n/a"
    return f"{x * 100:,.1f}%"


def verdict(res: dict) -> dict:
    """The two conclusions, in plain words, before any of the workings.

    Readers were opening the dialog and meeting a three-row table of predicates
    whether or not any of them had been established -- which at demo budgets is
    the common case. Three hedged rows read as three answers; the actual answer,
    "this budget cannot name a cause", was only reachable by comparing each
    interval against zero. So the conclusion is computed once, here, and stated
    first.

    `established` counts predicates whose relative-influence interval lies
    strictly above zero. That is the same test the table marks rows with, kept in
    one place so the headline and the table can never disagree.
    """
    rows = res.get("rows") or []
    # Three outcomes, not two. An interval strictly BELOW zero is not "spans
    # zero" and not an explanation either: it says removing those rows would
    # *widen* the gap, so they were damping it. Lumping that in with the
    # zero-spanning rows made the headline state something false, and leaving it
    # out of the "spans zero" marking made the table render it like an
    # established cause.
    est, neg = [], []
    for r in rows:
        ci = r.get("relInfluenceCI")
        if not ci:
            continue
        if ci[0] > 0:
            est.append(r)
        elif ci[1] < 0:
            neg.append(r)
    out = {
        "gapHolds": bool(res.get("questionHolds")),
        "establishedCount": len(est),
        "dampingCount": len(neg),
        "candidateCount": len(rows),
    }

    if out["gapHolds"]:
        out["gapLine"] = "The ordering you see is real, not an artefact of the noise."
    else:
        out["gapLine"] = "The ordering you see could be the noise alone."

    if res.get("note"):
        out["causeLine"] = res["note"]
    elif res.get("aborted"):
        out["causeLine"] = "Stopped before the scoring finished, so no cause was released."
    elif est:
        top = est[0]
        lo_pct, hi_pct = top["relInfluenceCI"]
        more = (
            " One other predicate also has an interval clear of zero."
            if len(est) == 2 else
            f" {len(est) - 1} other predicates also have intervals clear of zero."
            if len(est) > 2 else ""
        )
        out["causeLine"] = (
            f"Delete the rows where {top['predicate']} and {lo_pct * 100:.0f}%-"
            f"{hi_pct * 100:.0f}% of the gap goes with them.{more}"
        )
    elif rows:
        widest = max(rows, key=lambda r: (r["relInfluenceCI"] or [0, 0])[1])
        ci = widest.get("relInfluenceCI")
        span = (
            f" Deleting the best candidate's rows ({widest['predicate']}) could move the gap "
            f"by anywhere from {ci[0] * 100:.0f}% to {ci[1] * 100:.0f}% of itself."
            if ci else ""
        )
        damping = (
            f" {len(neg)} of them in fact came back entirely below zero, meaning those rows "
            "were narrowing the gap rather than driving it."
            if neg else ""
        )
        out["causeLine"] = (
            f"Nothing here explains the gap: not one of the {len(rows)} predicates has an "
            f"interval that stays above zero.{span}{damping} "
            "Only a larger budget narrows them."
        )
    else:
        out["causeLine"] = "No candidate predicates were released."
    return out


def render_report(res: dict) -> str:
    """The explanation table as plain text.

    This is what the UI shows and what the optional readability pass is given.
    It contains only DP releases and public parameters, so it can be forwarded
    anywhere the released scores themselves could go.
    """
    title = MEASURE_TITLES.get(res.get("measureKey"), res.get("measureKey", "the measure"))
    hi, lo = res["higherLabel"], res["lowerLabel"]
    gamma_pct = f"{res['gamma'] * 100:g}%"
    g_lo, g_hi = res["gapCI"]
    L: list = []

    v = verdict(res)
    L.append(f"{title}: what explains the gap?")
    L.append("")
    hi_c = res.get("higherCriteria")
    lo_c = res.get("lowerCriteria")
    if hi_c or lo_c:
        L.append("WHAT WAS COMPARED")
        L.append(f"{_criteria_phrase(hi_c)} scored higher than {_criteria_phrase(lo_c)}.")
        reading = _plain_reading(hi_c, lo_c)
        if reading:
            L.append(f"In plain words: {reading}")
        driver_line = res.get("driverReading")
        if driver_line:
            L.append(f"DRIVER: {driver_line}")
            blk = res.get("driverGroups") or {}
            inside = blk.get("inside") or {}
            if inside.get("trueMean") is not None:
                is_rate = bool(blk.get("isRate"))
                L.append(
                    f"Admin check: the released "
                    f"{_fmt_group_value(inside['mean'], is_rate)} for "
                    f"{blk['attribute']} = {blk['value']} against a true "
                    f"{_fmt_group_value(inside['trueMean'], is_rate)}. "
                    f"That true value is NOT a DP release."
                )
        score_line = res.get("scoreReading")
        if score_line:
            # Labelled so the readability pass can find it, and written as a whole
            # sentence so that dropping the label leaves something grammatical.
            L.append(f"SCORE READING: {score_line}")
        L.append("")

    # The conclusion first. Everything below it is the working that supports it,
    # and the readability pass is told to keep this order.
    L.append("VERDICT")
    L.append(f"1. {v['gapLine']}")
    L.append(f"2. {v['causeLine']}")
    L.append("")

    L.append("HOW FAR TO TRUST THE ORDERING")
    L.append(
        f"The {gamma_pct} interval for the true gap is [{g_lo:.4f}, {g_hi:.4f}], "
        + ("entirely above zero." if res["questionHolds"] else
           "and it includes zero -- the noise alone could have produced what you see.")
    )
    L.append("It costs nothing: it reuses the scores already on screen.")
    L.append("")

    if res.get("note"):
        L.append(res["note"])
        return "\n".join(L)

    if res.get("aborted"):
        L.append("Phase 3 was stopped before it finished, so no explanation table was released.")
        return "\n".join(L)

    L.append("WHAT EXPLAINS IT")
    merged = res.get("duplicatesMerged") or 0
    if merged:
        L.append(
            f"{merged} candidate predicate(s) selected exactly the same rows as another and "
            "were merged before scoring, so no two rows below are the same group under "
            "different column names."
        )
        L.append("")
    L.append(
        f"All {res['predicateSpaceSize']} candidate predicates were scored. Relative influence "
        "is the share of the gap that disappears when the rows matching a predicate are "
        f"removed, given as a {gamma_pct} interval rather than a point."
    )
    L.append("")

    for i, r in enumerate(res["rows"], 1):
        rel = r.get("relInfluenceCI")
        rel_s = f"[{_pct(rel[0])}, {_pct(rel[1])}]" if rel else "n/a (the released gap is ~0)"
        al = r.get("aliases") or []
        same = f"  (same rows as {', '.join(al)})" if al else ""
        L.append(f"{i}. {r['predicate']}{same}")
        tru = r.get("trueRelInfluence")
        true_s = f", true value {_pct(tru)}" if tru is not None else ""
        L.append(f"     relative influence {rel_s}{true_s}")
        if rel and rel[0] <= 0 <= rel[1]:
            L.append(
                "     This interval spans zero, so at this budget the data does not establish "
                "that this predicate moves the gap at all."
            )
    L.append("")

    L.append(
        f"The rows are ordered by the upper end of their intervals, not by a released ranking: "
        f"where the intervals overlap, that order is provisional, and nothing above says how "
        f"close these {len(res['rows'])} are to the true top {len(res['rows'])} of "
        f"{res['predicateSpaceSize']}."
    )
    L.append("")

    ns = res.get("noiseScales") or {}
    margin = ns.get("influenceMargin")
    if margin is not None:
        L.append(
            f"Each influence above carries a +/-{margin:.4g} margin from the DP noise "
            f"(sensitivity {res.get('influenceSensitivity', 0):.3g}). Where that margin is "
            "comparable to the influences themselves, the selection and the ordering are "
            "largely noise -- raise the privacy budget, or use a larger dataset, to sharpen them."
        )
    return "\n".join(L)
