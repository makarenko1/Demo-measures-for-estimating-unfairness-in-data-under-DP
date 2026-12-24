"""
proxy_repair_maxsat.py - Repair-based Unfairness Measure

Implements the Repair MaxSAT proxy for estimating unfairness.

Key Concept:
The repair measure estimates how much data modification is needed to achieve fairness.
It converts fairness criteria into logical constraints and uses a weighted MaxSAT solver
to find the minimal number of tuples that must be changed.

Algorithm:
1. Encode each tuple in the dataset as a Boolean variable
2. Convert fairness criteria (MVD constraints) into 3-CNF clauses
3. Add soft clauses (maximize satisfied clauses) and hard clauses (must satisfy)
4. Solve the MaxSAT problem to find the repair size
5. Process data in chunks for large datasets
6. Add Laplace noise for differential privacy

Features:
- Supports chunk-based processing for scalability
- Optional callbacks for progress tracking
- Configurable soft clause percentage for approximation
- Differential privacy via epsilon parameter
"""

import time
import gc
import threading
from itertools import combinations
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from z3 import Bool, Or, Not, Optimize, sat, set_param

# Z3's Python bindings put every Optimize() and Bool() built without an explicit
# Context into one process-wide default context, and that context is not safe to
# use from two threads at once -- doing so aborts the interpreter outright with
# "ASSERTION VIOLATION ... UNEXPECTED CODE WAS REACHED", taking the server down
# rather than raising.
#
# The server now has two callers that can be solving at the same time: /api/run
# streaming a repair measure, and /api/explain re-evaluating that measure once
# per explanation predicate. Both reach Z3 only through _repair_for_df, so one
# lock there serializes all of it. Solving is CPU-bound anyway, so this costs no
# real throughput; it only stops the two from interleaving inside Z3.
_Z3_LOCK = threading.Lock()


class ProxyRepairMaxSat:
    """
    ProxyRepairMaxSat - Repair-based unfairness measure using MaxSAT formulation

    Implementation of the proxy repair metric based on a MaxSAT formulation.
    Estimates the minimal data repair needed for fairness by treating the problem
    as a weighted MaxSAT optimization problem.

    This version assumes that the protected, response, and admissible sets
    each contain at most one attribute (a single column).

    Attributes:
        dataset (pd.DataFrame): The input dataset to analyze
    """

    def __init__(self, datapath=None, data=None):
        """
        Initialize the repair measure calculator
        
        Args:
            datapath: Path to CSV file (mutually exclusive with data)
            data: pandas DataFrame (mutually exclusive with datapath)
            
        Raises:
            ValueError: If both or neither datapath and data are provided
        """
        if (datapath is None and data is None) or (datapath is not None and data is not None):
            raise ValueError("Usage: Should pass either datapath or data itself")
        if datapath is not None:
            self.dataset = pd.read_csv(datapath)
        else:
            self.dataset = data
        # L1 sensitivity used for the Laplace mechanism (set by calculate() when epsilon is
        # given). calculate_stream() deliberately does not set it: a caller may interleave two
        # streams over one instance, and a shared attribute would report whichever ran last.
        self.last_sensitivity = None

    def calculate(
        self,
        fairness_criteria,
        epsilon=None,
        encode_and_clean=False,
        chunk_size: int | None = 100,
        soft_clauses_percentage: float = 1.0,
        on_chunk_complete: Optional[Callable[[float], None]] = None,
        blocks_by_index: bool = False,
    ):
        """
        Computes the proxy repair measure using a MaxSAT solver.

        Algorithm:
        1. For each criterion, prepare the data (encode and clean if requested)
        2. If chunk_size is None: process all data at once
           If chunk_size is set: process data in chunks and accumulate results
        3. For each chunk/dataset: solve MaxSAT problem to find repair size
        4. Sum repair counts across all chunks and criteria
        5. Add Laplace noise for differential privacy if epsilon is provided
        6. Call on_chunk_complete callback after each chunk (if provided)

        Parameters:
        -----------
        fairness_criteria : list[list[str]]
            Each criterion is [protected, response] or [protected, response, admissible]
            Example: [["gender", "hired"], ["age", "promoted", "education"]]
        
        epsilon : float or None
            Privacy budget for differential privacy
            If None: no noise added (non-private)
            If provided: Laplace noise added with scale = sensitivity / epsilon
        
        encode_and_clean : bool
            If True: label-encode categorical columns
            If False: use raw data as-is
        
        chunk_size : int or None
            If None: process all data at once
            If int: process data in chunks of this size, sum results
            Default 100: process in chunks of 100 rows
        
        soft_clauses_percentage : float (0.0 to 1.0)
            Fraction of soft clauses to include in solver
            1.0 (default): use all soft clauses
            0.5: use ~50% of soft clauses for faster approximation
        
        on_chunk_complete : Callable[[float], None] or None
            Optional callback function called after each chunk
            Receives the running total repair value as parameter
            Useful for progress tracking in UI

        blocks_by_index : bool
            If True: a row's block is its index label // chunk_size, not its position, so a
            subset of the data keeps the blocks of the full data and adding or removing one
            row changes one block only. Needs the integer index 0..n-1 of the full data.

        Returns
        -------
        float
            The estimated repair value (sum of repairs across all chunks/criteria)
            May be noised if epsilon is provided
        """
        # Clamp percentage to [0, 1]
        soft_clauses_percentage = max(0.0, min(1.0, soft_clauses_percentage))

        start_time = time.time()
        total_repair = 0

        for criterion in fairness_criteria:
            if len(criterion) not in [2, 3]:
                raise ValueError("Invalid input: each criterion must have 2 or 3 columns")

            protected_col, response_col, admissible_col = (
                criterion[0],
                criterion[1],
                None if len(criterion) == 2 else criterion[2],
            )
            cols = [protected_col, response_col] + (
                [admissible_col] if admissible_col is not None else []
            )

            # Prepare dataframe for this criterion
            if encode_and_clean:
                df = self._encode_and_clean(self.dataset, cols)
            else:
                df = self.dataset[cols]
            n_rows = len(df)

            if chunk_size is None:
                # Single chunk: full data
                chunk_repair = self._repair_for_df(
                    df, cols, admissible_col, soft_clauses_percentage
                )
                total_repair += chunk_repair
                if on_chunk_complete:
                    on_chunk_complete(total_repair)
            else:
                # Multiple chunks
                block = df.index.to_numpy() // chunk_size if blocks_by_index else np.arange(n_rows) // chunk_size
                for _, df_chunk in df.groupby(block, sort=True):
                    if df_chunk.empty:
                        continue
                    chunk_repair = self._repair_for_df(
                        df_chunk, cols, admissible_col, soft_clauses_percentage
                    )
                    total_repair += chunk_repair
                    if on_chunk_complete:
                        on_chunk_complete(total_repair)

        if epsilon is not None:
            sensitivity = 2 * len(fairness_criteria)
            self.last_sensitivity = sensitivity
            total_repair = total_repair + np.random.laplace(
                loc=0, scale=sensitivity / epsilon
            )

        elapsed_time = time.time() - start_time
        print(
            f"Repair MaxSAT: Proxy Repair MaxSAT for fairness criteria {fairness_criteria}: "
            f"{total_repair:.4f} with data size: {len(self.dataset)} and epsilon: "
            f"{epsilon if epsilon is not None else 'infinity'}. "
            f"Calculation took {elapsed_time:.3f} seconds."
        )
        return total_repair

    @staticmethod
    def add_noise(total: float, fairness_criteria, epsilon: float) -> float:
        """One private release of an exact total: the Laplace noise of :meth:`calculate`."""
        return float(total) + float(np.random.laplace(loc=0.0, scale=2 * len(fairness_criteria) / float(epsilon)))

    def calculate_stream(
        self,
        fairness_criteria,
        encode_and_clean: bool = False,
        chunk_size: int | None = 100,
        soft_clauses_percentage: float = 1.0,
        should_stop: Optional[Callable[[], bool]] = None,
    ):
        """Report progress as each chunk finishes, and the exact total once, at the end.

        This is a streaming-friendly variant of :meth:`calculate`.

        It yields None after each processed chunk, so the caller can show how far the run is,
        and the exact total as the last item. That total is not private: release it through
        :meth:`add_noise`. The running totals never leave this method. With one noise draw on all
        of them, the difference between two would be the exact repair cost of a chunk.

        Parameters are the same as :meth:`calculate`, with one addition:
        - should_stop: Optional callback that returns True when computation
          should stop early (e.g., client disconnected).

        Yields
        ------
        None or float
            None after each chunk; last, the exact total repair value.
        """
        soft_clauses_percentage = max(0.0, min(1.0, soft_clauses_percentage))

        start_time = time.time()
        total_repair = 0.0
        
        for criterion in fairness_criteria:
            if should_stop and should_stop():
                return

            if len(criterion) not in [2, 3]:
                raise ValueError("Invalid input: each criterion must have 2 or 3 columns")

            protected_col, response_col, admissible_col = (
                criterion[0],
                criterion[1],
                None if len(criterion) == 2 else criterion[2],
            )
            cols = [protected_col, response_col] + (
                [admissible_col] if admissible_col is not None else []
            )

            # Prepare dataframe for this criterion
            if encode_and_clean:
                df = self._encode_and_clean(self.dataset, cols)
            else:
                df = self.dataset[cols]
            n_rows = len(df)

            if chunk_size is None:
                if should_stop and should_stop():
                    return
                chunk_repair = self._repair_for_df(
                    df, cols, admissible_col, soft_clauses_percentage
                )
                total_repair += float(chunk_repair)
                yield None
            else:
                for start in range(0, n_rows, chunk_size):
                    if should_stop and should_stop():
                        return
                    end = start + chunk_size
                    df_chunk = df.iloc[start:end]
                    if df_chunk.empty:
                        continue
                    chunk_repair = self._repair_for_df(
                        df_chunk, cols, admissible_col, soft_clauses_percentage
                    )
                    total_repair += float(chunk_repair)
                    yield None

        print(
            f"Repair MaxSAT (stream): criteria {fairness_criteria} solved over {len(self.dataset)} "
            f"rows in {time.time() - start_time:.3f} seconds."
        )
        yield total_repair

    def _repair_for_df(
        self,
        df: pd.DataFrame,
        cols,
        admissible_col,
        soft_clauses_percentage: float,
    ) -> int:
        """
        Solve the MaxSAT problem for a single dataframe (full data or a chunk)
        and return the repair size for that chunk.
        """
        D = self._add_id(df, cols)
        if not D:
            return 0

        with _Z3_LOCK:
            return self._solve_locked(D, admissible_col, soft_clauses_percentage)

    def _solve_locked(self, D, admissible_col, soft_clauses_percentage: float) -> int:
        """The Z3 half of _repair_for_df. Call only while holding _Z3_LOCK.

        Every argument is passed in rather than stashed on self: two threads
        share one instance here, so instance state would race exactly where the
        lock is meant to prevent racing.
        """
        try:
            # Configure Z3 for better stability on Windows
            set_param('smt.random_seed', 0)
            set_param('sat.random_seed', 0)
            
            opt = Optimize()
            D_star = self._conversion_to_solving_general_3cnf(
                D, admissible_col, opt, soft_clauses_percentage
            )

            # Add timeout to prevent hanging
            opt.set('timeout', 30000)  # 30 seconds timeout
            
            result = opt.check()
            if result != sat:
                print("No satisfying assignment found for a chunk/criterion.")
                return 0

            model = opt.model()
            D_set = set(D)
            DR = {t for t in D_star if model.evaluate(Bool(f"x_{t}"), model_completion=True)}
            repair_size = len(D_set.symmetric_difference(DR))
            
            # Clean up Z3 context
            del opt
            del model
            gc.collect()
            
            return repair_size
            
        except Exception as e:
            print(f"Error in MaxSAT solving for chunk: {str(e)}")
            # Return 0 on error to continue processing
            gc.collect()
            return 0

    @staticmethod
    def _encode_and_clean(df, cols):
        """
        Cleans and label-encode selected columns.

        Drops rows with missing values and converts categorical entries
        into integer codes for the specified columns.

        Returns
        -------
        pandas.DataFrame
            A cleaned and encoded copy of the input data.
        """
        df = df.replace(["NA", "N/A", ""], pd.NA).dropna(subset=cols).copy()
        for c in cols:
            df[c] = LabelEncoder().fit_transform(df[c])
        return df

    @staticmethod
    def _add_id(df, cols):
        """
        Adds a local ID per distinct (S,O[,A]) and returns tuples for
        the MVD S, O, ID | A:

          - with admissible_col: (S, O, A, ID)
          - without admissible_col: (S, O, ID)
        """
        df_local = df[cols].copy()
        df_local["ID"] = df_local.groupby(cols).cumcount() + 1

        s_col, o_col = cols[0], cols[1]

        if len(cols) == 3:
            a_col = cols[2]
            # Use DataFrame -> tuples instead of explicit Python list comprehension join
            return list(
                df_local[[s_col, o_col, a_col, "ID"]].itertuples(index=False, name=None)
            )
        else:
            return list(
                df_local[[s_col, o_col, "ID"]].itertuples(index=False, name=None)
            )

    @staticmethod
    def _clause_key(t1, t2, t3):
        """
        Generates a unique key for a clause defined by three tuples.

        Used internally to avoid duplicate logical clauses.
        """
        return tuple(sorted([f"x_{t1}", f"x_{t2}", f"x_{t3}"]))

    @staticmethod
    def _conversion_to_solving_general_3cnf(D, admissible_col, opt, soft_clauses_percentage: float):
        """
        Converts a dataset into a 3-CNF MaxSAT formulation.

        Constructs:
          - D_star: the set of all tuple combinations satisfying MVD structure
                    (via pandas joins rather than pure Python list comprehensions)
          - Soft clauses: one per tuple, encouraging consistency with the data
          - Hard clauses: 3-CNF constraints enforcing fairness dependencies

        Only a fraction `soft_clauses_percentage` of soft clauses are added.

        Returns
        -------
            D_star (set of tuples)
        """
        if not D:
            return set()

        var_cache = {}

        def v(t):
            if t not in var_cache:
                var_cache[t] = Bool(f"x_{t}")
            return var_cache[t]

        D_set = set(D)
        arr = np.array(D, dtype=object)

        if admissible_col is not None:
            # D elements: (s, o, a, id)
            dfD = pd.DataFrame(arr, columns=["s", "o", "a", "id"])

            # ---- jdb construction (your D_star_df) ----
            dstar_frames = []
            for a_val, group in dfD.groupby("a"):
                S_df = group[["s"]].drop_duplicates()
                O_df = group[["o", "id"]].drop_duplicates()
                S_df["key"] = 1
                O_df["key"] = 1
                cart = S_df.merge(O_df, on="key").drop("key", axis=1)
                cart["a"] = a_val
                dstar_frames.append(cart)

            D_star_df = (
                pd.concat(dstar_frames, ignore_index=True)
                if dstar_frames
                else pd.DataFrame(columns=["s", "o", "id", "a"])
            )

            # D_star = set of tuples (this is the variable universe)
            D_star = set(D_star_df[["s", "o", "a", "id"]].itertuples(index=False, name=None))

            # ---- soft clauses over jdb ----
            if soft_clauses_percentage > 0.0:
                for t in D_star:
                    if soft_clauses_percentage < 1.0 and np.random.random() >= soft_clauses_percentage:
                        continue
                    x_t = v(t)
                    opt.add_soft(x_t if t in D_set else Not(x_t), weight=1)

            # ---- hard clauses over jdb x jdb ----
            # Iterate per a over jdb
            for a_val, group in D_star_df.groupby("a"):
                S_vals = group["s"].unique()
                O_pairs = group[["o", "id"]].drop_duplicates().to_records(index=False)
                O_pairs = list(O_pairs)

                for (o1, i1), (o2, i2) in combinations(O_pairs, 2):
                    for s1, s2 in combinations(S_vals, 2):
                        t1 = (s1, o1, a_val, i1)
                        t2 = (s2, o2, a_val, i2)
                        t3 = (s1, o2, a_val, i2)
                        opt.add(Or(Not(v(t1)), Not(v(t2)), v(t3)))

            return D_star

        else:
            # D elements: (s, o, id)
            dfD = pd.DataFrame(arr, columns=["s", "o", "id"])

            # ---- jdb construction: S × (o,id) ----
            S_df = dfD[["s"]].drop_duplicates()
            O_df = dfD[["o", "id"]].drop_duplicates()
            S_df["key"] = 1
            O_df["key"] = 1
            D_star_df = S_df.merge(O_df, on="key").drop("key", axis=1)

            D_star = set(D_star_df[["s", "o", "id"]].itertuples(index=False, name=None))

            # ---- soft clauses ----
            if soft_clauses_percentage > 0.0:
                for t in D_star:
                    if soft_clauses_percentage < 1.0 and np.random.random() >= soft_clauses_percentage:
                        continue
                    x_t = v(t)
                    opt.add_soft(x_t if t in D_set else Not(x_t), weight=1)

            # ---- hard clauses over jdb x jdb ----
            S_vals = D_star_df["s"].unique()
            O_pairs = D_star_df[["o", "id"]].drop_duplicates().to_records(index=False)
            O_pairs = list(O_pairs)

            for (o1, i1), (o2, i2) in combinations(O_pairs, 2):
                for s1, s2 in combinations(S_vals, 2):
                    t1 = (s1, o1, i1)
                    t2 = (s2, o2, i2)
                    t3 = (s1, o2, i2)
                    opt.add(Or(Not(v(t1)), Not(v(t2)), v(t3)))

            return D_star
