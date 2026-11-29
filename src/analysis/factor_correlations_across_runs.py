"""Reproducibility of latent factors across random seeds.

Given a dictionary with keys "corr_run{i}_run{j}" (or "corr_run_{i}_run_{j}") holding the correlation matrix
between the factors of run i (rows) and run j (columns), compute:
  1. % of factors that have a match in *all* other runs, per correlation threshold (matched_in_all_runs,
     factors_matched_in_all_runs for the factor IDs).
  2. Number (or %) of factors with a match, for every pair of runs, per correlation threshold (matched_pairwise).
  3. Chance level (permutation_null): the same statistics after permuting the genes of the target run, which
     keeps every factor's loading distribution but breaks the correspondence between runs. Needs the loadings
     (not only the correlations). Compare with the observed values with permutation_pvalue.
  4. Diagnostics (factor_correlations_diagnostics):
     - Sign check: in LIVI the sign of a DxC factor is arbitrary (a column of D_context and the matching column
       of the DxC decoder can flip together), so absolute correlations are used by default. The donor
       embeddings confirm this: in a real sign flip, the donor effects are anti-correlated as well.
     - "Hub" check: how often a single factor is chosen as best match by several factors of another run
       (expected when programmes are split/merged, suspicious if a few broad factors attract many matches).

The dictionary can be built with compute_factor_correlations:
  - symmetric: selected factors of run i x selected factors of run j (one key per pair, i < j);
  - directed (recommended): selected factors of run i x *all* factors of run j (one key per ordered pair).
    A selected factor whose counterpart exists in run j but was not selected there still counts as matched,
    so non-reproducibility is not confounded with discovery power.
Values can be numpy arrays or DataFrames (index/columns = factor names, used in the output tables).
"""

import itertools
import re
import warnings
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


KEY_PATTERN = re.compile(r"^corr_run_?(\d+)_run_?(\d+)$")


def compute_factor_correlations(
    selected: List[pd.DataFrame],
    all_factors: Optional[List[pd.DataFrame]] = None,
    factor_regex: str = r"F|factor",
) -> Dict[str, pd.DataFrame]:
    """Pearson correlations between the factors of different runs.

    selected: one DataFrame per run (rows = genes/donors, columns = selected factors).
    all_factors: optional, one DataFrame per run with *all* factors (same row type).
        If given, returns the directed correlations selected(run i) x all(run j) for every ordered pair (i, j),
        otherwise selected(run i) x selected(run j) for i < j.
    factor_regex: columns to keep (DataFrame.filter(regex=...)); check that it does not catch other columns.

    Rows are aligned on the index (genes/donors present in every DataFrame), so the order may differ between runs.
    Returns {"corr_run{i}_run{j}": DataFrame (index = row factors of run i, columns = column factors of run j)}.
    """
    targets = selected if all_factors is None else all_factors
    if len(targets) != len(selected):
        raise ValueError("selected and all_factors must have one DataFrame per run.")
    selected = [fs.filter(regex=factor_regex) for fs in selected]
    targets = [fs.filter(regex=factor_regex) for fs in targets]

    common = selected[0].index
    for fs in selected[1:] + targets:
        common = common.intersection(fs.index)
    n_rows = {len(fs) for fs in selected + targets}
    if len(common) < max(n_rows):
        print(f"Aligning on {len(common)} shared rows (DataFrames have {sorted(n_rows)} rows).")

    def standardise(fs):
        X = fs.loc[common].to_numpy(dtype=float)
        return (X - X.mean(axis=0)) / X.std(
            axis=0
        )  # constant columns -> NaN, set to 0 in get_corr

    sel_z = [standardise(fs) for fs in selected]
    tgt_z = sel_z if all_factors is None else [standardise(fs) for fs in targets]
    pairs = (itertools.combinations if all_factors is None else itertools.permutations)(
        range(len(selected)), 2
    )
    factor_corrs = {}
    for i, j in pairs:
        factor_corrs[f"corr_run{i}_run{j}"] = pd.DataFrame(
            sel_z[i].T @ tgt_z[j] / len(common),
            index=selected[i].columns,
            columns=targets[j].columns,
        )
    return factor_corrs


def _parse_key(key: str):
    m = KEY_PATTERN.match(key)
    if m is None:
        raise KeyError(f"Unexpected key {key!r}, expected 'corr_run{{i}}_run{{j}}'.")
    return int(m.group(1)), int(m.group(2))


def _find_key(corr_dict: Dict[str, np.ndarray], i: int, j: int) -> Optional[str]:
    for key in (f"corr_run{i}_run{j}", f"corr_run_{i}_run_{j}"):
        if key in corr_dict:
            return key
    return None


def is_directed(corr_dict: Dict[str, np.ndarray]) -> bool:
    """True if i -> j and j -> i are different comparisons (e.g. selected x all factors).

    False if only one direction is stored per pair, or if both are stored but are transposes of
    each other (e.g. all x all factors).
    """
    keys = {_parse_key(key): key for key in corr_dict}
    for (i, j), key in keys.items():
        if (j, i) in keys:
            A, B = np.asarray(corr_dict[key], dtype=float), np.asarray(
                corr_dict[keys[(j, i)]], dtype=float
            )
            if A.shape != B.T.shape or not np.allclose(A, B.T, equal_nan=True):
                return True
    return False


def get_corr(corr_dict: Dict[str, np.ndarray], i: int, j: int, use_abs: bool = True) -> np.ndarray:
    """Return the (factors of run i) x (factors of run j) matrix.

    If only j -> i is stored, its transpose is used, unless the dictionary is directed.
    """
    key = _find_key(corr_dict, i, j)
    if key is not None:
        C = np.asarray(corr_dict[key], dtype=float)
    else:
        key = _find_key(corr_dict, j, i)
        if key is None:
            raise KeyError(f"No correlation matrix for runs {i} and {j} in corr_dict.")
        if is_directed(corr_dict):
            raise KeyError(
                f"corr_run{i}_run{j} missing; in a directed dictionary it is not the transpose of {key}."
            )
        C = np.asarray(corr_dict[key], dtype=float).T
    # Factors with zero variance give NaN correlations
    C = np.nan_to_num(C, nan=0.0)
    return np.abs(C) if use_abs else C


def factor_names(corr_dict: Dict[str, np.ndarray], i: int, j: int):
    """(row names, column names) of the run i x run j matrix; positions if the values are plain
    arrays."""
    key = _find_key(corr_dict, i, j)
    transpose = key is None
    M = corr_dict[_find_key(corr_dict, j, i) if transpose else key]
    if isinstance(M, pd.DataFrame):
        names = (M.index.to_numpy(), M.columns.to_numpy())
    else:
        names = (np.arange(M.shape[0]), np.arange(M.shape[1]))
    return names[::-1] if transpose else names


def best_match_corr(C: np.ndarray) -> np.ndarray:
    """For each row factor, the correlation to its best-matching column factor.

    Several factors can match the same one, so programmes split/merged between runs still count as
    matched.
    """
    return C.max(axis=1)


def infer_runs(corr_dict: Dict[str, np.ndarray]) -> list:
    runs = set()
    for key in corr_dict:
        runs.update(_parse_key(key))
    return sorted(runs)


def matched_in_all_runs(
    corr_dict: Dict[str, np.ndarray],
    thresholds: Sequence[float] = THRESHOLDS,
    runs: Optional[Sequence[int]] = None,
    use_abs: bool = True,
) -> np.ndarray:
    """% of factors of a reference run matched in all other runs.

    Every run is used as reference in turn; returns array of shape (n_runs, n_thresholds).
    """
    runs = infer_runs(corr_dict) if runs is None else list(runs)
    pct = np.zeros((len(runs), len(thresholds)))
    for r, ref in enumerate(runs):
        others = [j for j in runs if j != ref]
        best = np.column_stack(
            [best_match_corr(get_corr(corr_dict, ref, j, use_abs)) for j in others]
        )
        # A factor is only as reproducible as its weakest match
        worst = best.min(axis=1)
        pct[r] = [(worst >= t).mean() * 100 for t in thresholds]
    return pct


def factors_matched_in_all_runs(
    corr_dict: Dict[str, np.ndarray],
    reference,
    thresholds: Sequence[float] = THRESHOLDS,
    runs: Optional[Sequence[int]] = None,
    use_abs: bool = True,
) -> Dict[float, list]:
    """Factors of a reference run that have a match in all other runs, per correlation threshold.

    A factor of the reference run is matched in all runs if, in every other run, its best-matching factor
    has a correlation >= threshold (same criterion as matched_in_all_runs).

    Parameters
    ----------
        corr_dict (Dict[str, np.ndarray]): Output of compute_factor_correlations (keys "corr_run{i}_run{j}").
        reference (int or str): The reference run, as a run number (3) or as in the keys ("run3").
        thresholds (Sequence[float]): Correlation thresholds.
        runs (Optional[Sequence[int]]): Runs to require a match in (plus the reference); all runs if None.
        use_abs (bool): Use absolute correlations (default, as factor signs are arbitrary in LIVI).

    Returns
    -------
        Dict[float, list]: For each threshold, the IDs of the reference run's factors matched in all other runs.
            IDs are the factor names if the correlation matrices are DataFrames (as returned by
            compute_factor_correlations), otherwise 0-based positions.

    Example
    -------
        matched = factors_matched_in_all_runs(corr_dict, reference="run3", thresholds=[0.5, 0.7])
        matched[0.7]  # factors of run 3 with a match (|r| >= 0.7) in every other run
    """
    if isinstance(reference, str):
        m = re.fullmatch(r"(?:run_?)?(\d+)", reference)
        if m is None:
            raise ValueError(f"Unexpected reference {reference!r}, expected e.g. 'run3' or 3.")
        reference = int(m.group(1))
    runs = infer_runs(corr_dict) if runs is None else list(runs)
    if reference not in infer_runs(corr_dict):
        raise ValueError(
            f"Run {reference} not found in corr_dict (runs: {infer_runs(corr_dict)})."
        )
    others = [j for j in runs if j != reference]
    best = np.column_stack(
        [best_match_corr(get_corr(corr_dict, reference, j, use_abs)) for j in others]
    )
    # A factor is only as reproducible as its weakest match
    worst = best.min(axis=1)
    names = factor_names(corr_dict, reference, others[0])[0]
    return {t: names[worst >= t].tolist() for t in thresholds}


def permutation_null(
    selected: List[pd.DataFrame],
    all_factors: Optional[List[pd.DataFrame]] = None,
    n_perm: int = 100,
    factor_regex: str = r"F|factor",
    seed: int = 0,
) -> Dict[tuple, np.ndarray]:
    """Best-match correlations expected by chance, by permuting the rows (genes) of the target run.

    Takes the same input as compute_factor_correlations. In each permutation, the rows of every run are
    shuffled with one permutation per run, applied to all of that run's factors. For each ordered pair (i, j),
    the selected factors of run i (not permuted) are then correlated with the permuted factors of run j and
    matched to their best match, exactly as for the observed correlations.

    What is kept and what is broken
    -------------------------------
    - Kept: the values of every factor (its sparsity and spread, which set how high a chance correlation
      can be), the correlations between the factors of a run (the permutation is the same for all of them),
      and the number of candidate factors in run j (best of all 700 factors in the directed design).
    - Broken: the pairing of the rows between runs, i.e. any shared gene programme.
    Genes that load strongly on many factors are not kept as such (they are shuffled like any other gene),
    so this is the less strict null.

    Parameters
    ----------
        selected (List[pd.DataFrame]): One DataFrame per run (rows = genes, columns = selected factors).
        all_factors (Optional[List[pd.DataFrame]]): One DataFrame per run with all factors (directed design).
            If None, the selected factors of run j are permuted (symmetric design).
        n_perm (int): Number of permutations.
        factor_regex (str): Columns to keep, as in compute_factor_correlations.
        seed (int): Seed of the random number generator.

    Returns
    -------
        Dict[tuple, np.ndarray]: {(i, j): array (n_perm, n_selected_factors_of_run_i)} with the absolute
            correlation of each selected factor of run i with its best match in the permuted run j.
            Runs are numbered by their position in `selected`, as in compute_factor_correlations.

    Example
    -------
        null_best = permutation_null(selected, all_factors, n_perm=100)
        null_pct = null_matched_in_all_runs(null_best)
        permutation_pvalue(matched_in_all_runs(corr_dict), null_pct)
    """
    targets = selected if all_factors is None else all_factors
    if len(targets) != len(selected):
        raise ValueError("selected and all_factors must have one DataFrame per run.")
    selected = [fs.filter(regex=factor_regex) for fs in selected]
    targets = [fs.filter(regex=factor_regex) for fs in targets]
    common = selected[0].index
    for fs in selected[1:] + targets:
        common = common.intersection(fs.index)

    def standardise(fs):
        X = fs.loc[common].to_numpy(dtype=np.float64)
        Z = (X - X.mean(axis=0)) / X.std(axis=0)
        return np.nan_to_num(Z, nan=0.0).astype(
            np.float32
        )  # constant columns -> 0, as in get_corr

    sel_z = [standardise(fs) for fs in selected]
    tgt_z = sel_z if all_factors is None else [standardise(fs) for fs in targets]
    n_rows, n_runs = len(common), len(selected)
    pairs = list(itertools.permutations(range(n_runs), 2))
    null_best = {(i, j): np.empty((n_perm, sel_z[i].shape[1])) for i, j in pairs}
    rng = np.random.default_rng(seed)
    for p in range(n_perm):
        # Standardisation is unchanged by permuting rows, so the permuted columns stay standardised
        permuted = [Z[rng.permutation(n_rows)] for Z in tgt_z]
        for i, j in pairs:
            null_best[(i, j)][p] = np.abs(sel_z[i].T @ permuted[j]).max(axis=1) / n_rows
    return null_best


def null_matched_in_all_runs(
    null_best: Dict[tuple, np.ndarray], thresholds: Sequence[float] = THRESHOLDS
) -> np.ndarray:
    """matched_in_all_runs for every permutation of permutation_null.

    Returns
    -------
        np.ndarray: Shape (n_perm, n_runs, n_thresholds), % of a run's factors matched in all other runs.
    """
    runs = sorted({i for i, _ in null_best})
    n_perm = next(iter(null_best.values())).shape[0]
    pct = np.zeros((n_perm, len(runs), len(thresholds)))
    for r, ref in enumerate(runs):
        worst = np.min(
            np.stack([null_best[(ref, j)] for j in runs if j != ref]), axis=0
        )  # (n_perm, n_factors)
        pct[:, r] = np.stack([(worst >= t).mean(axis=1) * 100 for t in thresholds], axis=1)
    return pct


def null_matched_pairwise(
    null_best: Dict[tuple, np.ndarray],
    thresholds: Sequence[float] = THRESHOLDS,
    both_directions: bool = True,
    percent: bool = False,
):
    """matched_pairwise for every permutation of permutation_null.

    Returns
    -------
        (np.ndarray, list): Array of shape (n_perm, n_pairs, n_thresholds) with counts (or % if percent=True),
            and the pairs in the same order as matched_pairwise.
    """
    runs = sorted({i for i, _ in null_best})
    pairs = run_pairs(runs, both_directions)
    n_perm = next(iter(null_best.values())).shape[0]
    n_matched = np.zeros((n_perm, len(pairs), len(thresholds)))
    for p, pair in enumerate(pairs):
        best = null_best[pair]
        n_matched[:, p] = np.stack(
            [
                (best >= t).mean(axis=1) * 100 if percent else (best >= t).sum(axis=1)
                for t in thresholds
            ],
            axis=1,
        )
    return n_matched, pairs


def permutation_pvalue(
    observed: np.ndarray,
    null: np.ndarray,
    thresholds: Sequence[float] = THRESHOLDS,
    per_unit: bool = False,
) -> pd.DataFrame:
    """One-sided permutation p-value: is the observed % of matched factors higher than expected by chance?

    p = (1 + number of permutations with a null value >= observed) / (1 + n_perm).
    The +1 counts the observed data as one of the permutations, so p is never 0; its smallest possible value
    is 1 / (n_perm + 1) (e.g. 0.001 with 999 permutations). When no permutation reaches the observed value,
    report p < 1 / n_perm, or p <= 1 / (n_perm + 1), rather than the number itself.

    Parameters
    ----------
        observed (np.ndarray): matched_in_all_runs (n_runs, n_thresholds) or matched_pairwise (n_pairs,
            n_thresholds) on the real data.
        null (np.ndarray): The matching null_matched_in_all_runs or null_matched_pairwise output,
            shape (n_perm, n_runs or n_pairs, n_thresholds). Must use the same factor sets and `percent`.
        thresholds (Sequence[float]): Correlation thresholds matching the last axis.
        per_unit (bool): False (default): one test per threshold on the mean over runs (or pairs).
            True: one test per run (or pair) and threshold, using that run's (or pair's) null.

    Returns
    -------
        pd.DataFrame: Per threshold (and unit if per_unit): observed, null mean, null 97.5th percentile,
            number of permutations >= observed, and p_value.

    Example
    -------
        permutation_pvalue(matched_in_all_runs(corr_dict), null_matched_in_all_runs(null_best))
    """
    observed, null = np.asarray(observed, dtype=float), np.asarray(null, dtype=float)
    if null.shape[1:] != observed.shape:
        raise ValueError(f"null has shape {null.shape}, expected (n_perm, *{observed.shape}).")
    n_perm = null.shape[0]
    if per_unit:
        obs, nul = observed, null
    else:
        obs, nul = observed.mean(axis=0, keepdims=True), null.mean(axis=1, keepdims=True)
    n_ge = (nul >= obs[None]).sum(axis=0)  # (n_units, n_thresholds)
    rows = []
    for u in range(obs.shape[0]):
        for t_i, t in enumerate(thresholds):
            rows.append(
                {
                    **({"unit": u} if per_unit else {}),
                    "threshold": t,
                    "observed": obs[u, t_i],
                    "null_mean": nul[:, u, t_i].mean(),
                    "null_97.5": np.percentile(nul[:, u, t_i], 97.5),
                    "n_perm_ge_observed": int(n_ge[u, t_i]),
                    "n_perm": n_perm,
                    "p_value": (1 + n_ge[u, t_i]) / (1 + n_perm),
                }
            )
    return pd.DataFrame(rows)


def null_best_match_quantiles(
    null_best: Dict[tuple, np.ndarray], q: Sequence[float] = (0.95, 0.99, 0.999)
):
    """Quantiles of the best-match correlation expected by chance (pooled over pairs, factors,
    permutations).

    E.g. the 0.99 quantile can be used as a data-driven threshold: a match above it is rarely
    reached by chance. Returns a pd.Series indexed by q.
    """
    pooled = np.concatenate([b.ravel() for b in null_best.values()])
    return pd.Series(np.quantile(pooled, q), index=list(q), name="null best-match |r|")


def run_pairs(runs: Sequence[int], both_directions: bool = True) -> list:
    if both_directions:
        return list(itertools.permutations(runs, 2))
    return list(itertools.combinations(runs, 2))


def matched_pairwise(
    corr_dict: Dict[str, np.ndarray],
    thresholds: Sequence[float] = THRESHOLDS,
    runs: Optional[Sequence[int]] = None,
    use_abs: bool = True,
    both_directions: bool = True,
    percent: bool = False,
):
    """Number of factors of run i matched in run j, for every directed pair (i, j).

    percent=True: % of the factors of run i instead (denominator = number of factors of run i, so
    runs with different numbers of factors are handled correctly).

    Best match is not symmetric (i -> j can differ from j -> i when programmes are split/merged),
    so by default both directions are counted. both_directions=False only uses i < j. Returns
    (array of shape (n_pairs, n_thresholds), list of pairs).
    """
    runs = infer_runs(corr_dict) if runs is None else list(runs)
    pairs = run_pairs(runs, both_directions)
    n_matched = np.zeros((len(pairs), len(thresholds)))
    for p, (i, j) in enumerate(pairs):
        best = best_match_corr(get_corr(corr_dict, i, j, use_abs))
        n_matched[p] = [
            (best >= t).mean() * 100 if percent else (best >= t).sum() for t in thresholds
        ]
    return n_matched, pairs


def symmetric_pairwise(n_matched: np.ndarray, pairs: Sequence[tuple]):
    """Average the i -> j and j -> i counts; returns (array (n_unordered_pairs, n_thresholds),
    pairs)."""
    idx = {pair: p for p, pair in enumerate(pairs)}
    unordered = [(i, j) for (i, j) in pairs if i < j]
    sym = np.stack([(n_matched[idx[(i, j)]] + n_matched[idx[(j, i)]]) / 2 for (i, j) in unordered])
    return sym, unordered


def best_match_usage(
    corr_dict: Dict[str, np.ndarray],
    thresholds: Sequence[float] = THRESHOLDS,
    runs: Optional[Sequence[int]] = None,
    use_abs: bool = True,
):
    """How often target factors are chosen as best match, for every directed pair (i -> j).

    Only matches with correlation >= threshold count. Returns a dict of arrays (n_pairs, n_thresholds):
      max_times_chosen: largest number of factors of run i sharing the same best match in run j
      pct_shared:       % of matched factors of run i whose partner in run j is also chosen by another factor
      n_hubs:           number of factors of run j chosen by >= 2 factors of run i
    and the list of directed pairs.
    """
    runs = infer_runs(corr_dict) if runs is None else list(runs)
    pairs = run_pairs(runs, both_directions=True)
    out = {
        k: np.zeros((len(pairs), len(thresholds)))
        for k in ("max_times_chosen", "pct_shared", "n_hubs")
    }
    for p, (i, j) in enumerate(pairs):
        C = get_corr(corr_dict, i, j, use_abs)
        idx, best = C.argmax(axis=1), C.max(axis=1)
        for t_i, t in enumerate(thresholds):
            matched = best >= t
            counts = np.bincount(idx[matched], minlength=C.shape[1])
            out["max_times_chosen"][p, t_i] = counts.max()
            out["pct_shared"][p, t_i] = (
                (counts[idx[matched]] > 1).mean() * 100 if matched.any() else np.nan
            )
            out["n_hubs"][p, t_i] = (counts > 1).sum()
    return out, pairs


def top_hubs(
    corr_dict: Dict[str, np.ndarray],
    threshold: float,
    runs: Optional[Sequence[int]] = None,
    use_abs: bool = True,
    min_times_chosen: int = 2,
) -> pd.DataFrame:
    """Table of target factors chosen as best match by >= min_times_chosen factors (corr >=
    threshold).

    Factors are given by name if the correlation matrices are DataFrames, otherwise by 0-based
    position.
    """
    runs = infer_runs(corr_dict) if runs is None else list(runs)
    rows = []
    for i, j in run_pairs(runs, both_directions=True):
        C = get_corr(corr_dict, i, j, use_abs)
        row_names, col_names = factor_names(corr_dict, i, j)
        idx, best = C.argmax(axis=1), C.max(axis=1)
        matched = np.where(best >= threshold)[0]
        counts = np.bincount(idx[matched], minlength=C.shape[1])
        for f in np.where(counts >= min_times_chosen)[0]:
            query = matched[idx[matched] == f]
            rows.append(
                {
                    "query_run": i,
                    "target_run": j,
                    "target_factor": col_names[f],
                    "n_times_chosen": counts[f],
                    "mean_corr": best[query].mean(),
                    "query_factors": ",".join(map(str, row_names[query])),
                }
            )
    cols = [
        "query_run",
        "target_run",
        "target_factor",
        "n_times_chosen",
        "mean_corr",
        "query_factors",
    ]
    return pd.DataFrame(rows, columns=cols).sort_values(
        "n_times_chosen", ascending=False, ignore_index=True
    )


def sign_check(
    corr_dict: Dict[str, np.ndarray],
    thresholds: Sequence[float] = THRESHOLDS,
    runs: Optional[Sequence[int]] = None,
) -> pd.DataFrame:
    """For every directed pair (i -> j), match each factor by |r| and count how many matches are
    negative.

    With arbitrary signs, roughly half of the matches are expected to be negative; with
    identifiable signs, close to none.

    Alternative to sign_check_with_embeddings when the donor embeddings are not available. It only
    uses the gene loadings, so it cannot tell a real sign flip (loadings and donor effects both
    flipped) from two factors whose loadings happen to be anti-correlated; a UserWarning says so.
    Prefer sign_check_with_embeddings (or factor_correlations_diagnostics) whenever the donor
    embeddings exist.
    """
    warnings.warn(
        "sign_check uses only the gene loadings. If factor signs are arbitrary, about 50% of the best matches "
        "are expected to be negative (close to 0% if signs are identifiable), which supports using absolute "
        "correlations. However, a single negative match may be a sign flip or simply anti-correlated loadings, "
        "which this check cannot tell apart. Use sign_check_with_embeddings (or factor_correlations_diagnostics) "
        "to confirm sign flips with the donor embeddings.",
        UserWarning,
        stacklevel=2,
    )
    runs = infer_runs(corr_dict) if runs is None else list(runs)
    rows = []
    for i, j in run_pairs(runs, both_directions=True):
        C = get_corr(corr_dict, i, j, use_abs=False)
        signed_best = C[np.arange(C.shape[0]), np.abs(C).argmax(axis=1)]
        for t in thresholds:
            matched = np.abs(signed_best) >= t
            rows.append(
                {
                    "query_run": i,
                    "target_run": j,
                    "threshold": t,
                    "n_matched_abs": matched.sum(),
                    "n_matched_signed": (signed_best >= t).sum(),
                    "n_negative": (signed_best <= -t).sum(),
                    "pct_negative": (
                        (signed_best[matched] < 0).mean() * 100 if matched.any() else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def _column_corr(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pearson correlation between columns of A and the matching columns of B."""
    A = (A - A.mean(axis=0)) / A.std(axis=0)
    B = (B - B.mean(axis=0)) / B.std(axis=0)
    return (A * B).mean(axis=0)


def sign_check_with_embeddings(
    corr_dict: Dict[str, np.ndarray],
    D_dict: Dict[int, np.ndarray],
    threshold: float = 0.5,
    runs: Optional[Sequence[int]] = None,
) -> pd.DataFrame:
    """Confirm sign flips using the donor embeddings (D_context weights, donors x factors per run).

    For each factor matched by |r| >= threshold on the loadings, correlate the donor effects of the
    two factors. A real sign flip has anti-correlated loadings *and* anti-correlated donor effects
    (same product). Donors must be in the same order in every run. If D_dict values are DataFrames
    (columns = factor names, as in the correlation DataFrames), factors are selected by name, which
    is required when the correlations use subsets of factors (e.g. selected x all).
    """
    runs = infer_runs(corr_dict) if runs is None else list(runs)
    rows = []
    for i, j in run_pairs(runs, both_directions=True):
        C = get_corr(corr_dict, i, j, use_abs=False)
        row_names, col_names = factor_names(corr_dict, i, j)
        idx = np.abs(C).argmax(axis=1)
        r_loadings = C[np.arange(C.shape[0]), idx]
        matched = np.where(np.abs(r_loadings) >= threshold)[0]
        if len(matched) == 0:
            continue
        if isinstance(D_dict[i], pd.DataFrame) and isinstance(D_dict[j], pd.DataFrame):
            Di = D_dict[i][row_names[matched]].to_numpy(dtype=float)
            Dj = D_dict[j][col_names[idx[matched]]].to_numpy(dtype=float)
        else:
            Di, Dj = np.asarray(D_dict[i], dtype=float), np.asarray(D_dict[j], dtype=float)
            if Di.shape[1] != C.shape[0] or Dj.shape[1] != C.shape[1]:
                raise ValueError(
                    f"D embeddings of runs {i}/{j} have {Di.shape[1]}/{Dj.shape[1]} factors, but the correlation "
                    f"matrix is {C.shape[0]} x {C.shape[1]}. Pass DataFrames with factor names as columns."
                )
            Di, Dj = Di[:, matched], Dj[:, idx[matched]]
        r_donors = _column_corr(Di, Dj)
        rows.append(
            pd.DataFrame(
                {
                    "query_run": i,
                    "target_run": j,
                    "query_factor": row_names[matched],
                    "target_factor": col_names[idx[matched]],
                    "r_loadings": r_loadings[matched],
                    "r_donor_effects": r_donors,
                    "same_sign": np.sign(r_loadings[matched]) == np.sign(r_donors),
                }
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def plot_best_match_usage(usage: Dict[str, np.ndarray], thresholds: Sequence[float] = THRESHOLDS):
    """Two-panel scatterplot of how often factors share the same best match (many-to-one matches),
    per threshold.

    With best matching, several factors of run i can have the same factor of run j as their best match.
    This is expected when a programme is split into several factors in one run and merged into one factor in
    another. It is suspicious if a few broad factors (e.g. library size, mitochondrial or stress genes) are the
    best match of many factors, as this inflates the number of matched factors. Use top_hubs to see which
    factors are involved.

    What is plotted
    ---------------
    Only matches with correlation >= threshold are counted.
    - Left panel: % of the matched factors of run i whose best match in run j is also the best match of at
      least one other factor of run i. Close to 0% means the matches are essentially one-to-one.
    - Right panel: the largest number of factors of run i that share a single best match in run j.
      1 means no sharing; values of 2-3 point to split/merged programmes, much larger values to hub factors.
    In both panels, grey points are the directed comparisons (run i -> run j), with a small horizontal jitter,
    and the purple line and error bars are the mean ± SD (ddof=0) over the directed comparisons.
    At thresholds where a comparison has no match, the left panel has no value for it (NaN, left out of the
    mean and SD) and the right panel shows 0.

    Parameters
    ----------
        usage (Dict[str, np.ndarray]): First output of best_match_usage. Uses the keys "pct_shared" and
            "max_times_chosen", each of shape (n_pairs, n_thresholds).
        thresholds (Sequence[float]): Correlation thresholds matching the columns of the arrays in `usage`.

    Returns
    -------
        matplotlib.figure.Figure: The figure with both panels.

    Example
    -------
        usage, pairs = best_match_usage(corr_dict)
        fig = plot_best_match_usage(usage)
    """
    thresholds = np.asarray(thresholds)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    panels = [
        (
            "pct_shared",
            "% of matched factors sharing\ntheir best match with another factor",
            (0, 103),
        ),
        ("max_times_chosen", "Max. times a single factor\nis chosen as best match", None),
    ]
    rng = np.random.default_rng(0)
    for ax, (key, ylabel, ylim) in zip(axes, panels):
        vals = usage[key]
        for p in range(vals.shape[0]):
            jitter = rng.uniform(-0.01, 0.01, len(thresholds))
            ax.scatter(
                thresholds + jitter,
                vals[p],
                s=12,
                alpha=0.4,
                color="grey",
                label="individual directed pairs (i → j)" if p == 0 else None,
            )
        with warnings.catch_warnings():  # all-NaN columns at thresholds without any match
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mean, sd = np.nanmean(vals, axis=0), np.nanstd(vals, axis=0)
        ax.errorbar(
            thresholds,
            mean,
            yerr=sd,
            fmt="o-",
            capsize=3,
            color="tab:purple",
            label="mean ± SD over pairs",
        )
        ax.set_xlabel("Correlation threshold")
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xticks(thresholds)
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False)
    fig.suptitle("Best-match usage (many-to-one matches)")
    return fig


def factor_correlations_diagnostics(
    corr_dict: Dict[str, np.ndarray],
    D_dict: Dict[int, np.ndarray],
    thresholds: Sequence[float] = THRESHOLDS,
    sign_threshold: float = 0.5,
    hub_threshold: float = 0.5,
    runs: Optional[Sequence[int]] = None,
    plot: bool = True,
    verbose: bool = True,
) -> dict:
    """Check the two assumptions behind the matching: absolute correlations, and best (many-to-one) matches.

    1. Are absolute correlations justified? (sign_check_with_embeddings)
       Each factor is matched by |r| of the gene loadings, using the signed correlations. In LIVI, flipping the
       sign of a DxC factor's loadings together with its column of D_context leaves the model unchanged.
       If a negative loading correlation is such a sign flip, the donor effects of the two factors are
       anti-correlated too, so the loading and donor correlations have the same sign.
       - Justified: a sizeable fraction of the matches is negative, and most of them have negative donor
         correlations (`same_sign` high among the negative matches, median r_donor_effects < 0).
       - Not needed: (almost) no negative matches; absolute and signed correlations give the same matches.
       - Suspicious: negative matches whose donor effects are positively correlated (`same_sign` low): the
         loadings are anti-correlated without a matching flip of the donor effects.
    2. Is a single factor the best match of several factors? (best_match_usage, plot_best_match_usage,
       top_hubs)
       Several factors of run i can have the same best match in run j. A few factors per target (2-3) are
       expected when a programme is split into several factors in one run and merged in another. A target
       chosen by many factors (a "hub", e.g. a broad library-size or stress programme) would inflate the
       number of matched factors.

    Parameters
    ----------
        corr_dict (Dict[str, np.ndarray]): Output of compute_factor_correlations (keys "corr_run{i}_run{j}"),
            gene-loading correlations. Signed correlations are needed for the sign check.
        D_dict (Dict[int, np.ndarray]): Donor embeddings per run (keys = run numbers as in corr_dict, values =
            donors x factors, e.g. `{run}_U_embedding.tsv`). Use DataFrames with the factor names of corr_dict
            as columns when the correlations use subsets of factors (e.g. selected x all). Donors must be in
            the same order in every run.
        thresholds (Sequence[float]): Correlation thresholds for the best-match usage (hub) check.
        sign_threshold (float): Only matches with |r| (loadings) >= sign_threshold are used in the sign check.
        hub_threshold (float): Correlation threshold for the table of hub factors.
        runs (Optional[Sequence[int]]): Runs to use; all runs in corr_dict if None.
        plot (bool): Draw the best-match usage figure (plot_best_match_usage).
        verbose (bool): Print a short summary of both checks.

    Returns
    -------
        dict with
            "sign_flips" (pd.DataFrame): Output of sign_check_with_embeddings, one row per matched factor.
            "sign_summary" (pd.DataFrame): Positive and negative loading matches: number, % of the matches,
                median donor-effect correlation, % with donor effects of the same sign as the loadings.
            "usage" (dict), "usage_pairs" (list): Output of best_match_usage.
            "hubs" (pd.DataFrame): Output of top_hubs at hub_threshold.
            "figure" (matplotlib.figure.Figure or None): Output of plot_best_match_usage.

    Example
    -------
        D_dict = {k: D.rename(columns=...) for k, D in enumerate(D_embeddings)}  # same factor names as corr_dict
        diag = factor_correlations_diagnostics(corr_dict, D_dict)
        diag["sign_summary"]
        diag["figure"].savefig("best_match_usage.pdf")
    """
    runs = infer_runs(corr_dict) if runs is None else list(runs)

    # 1. Sign check with the donor embeddings
    flips = sign_check_with_embeddings(corr_dict, D_dict, sign_threshold, runs)
    rows = []
    if len(flips):
        for label, mask in (
            ("positive", flips["r_loadings"] > 0),
            ("negative", flips["r_loadings"] < 0),
        ):
            sub = flips[mask]
            rows.append(
                {
                    "loading_correlation": label,
                    "n_matches": len(sub),
                    "pct_of_matches": len(sub) / len(flips) * 100,
                    "median_r_donor_effects": (
                        sub["r_donor_effects"].median() if len(sub) else np.nan
                    ),
                    "pct_same_sign": sub["same_sign"].mean() * 100 if len(sub) else np.nan,
                }
            )
    sign_summary = pd.DataFrame(rows)

    # 2. Many-to-one matches
    usage, usage_pairs = best_match_usage(corr_dict, thresholds, runs)
    hubs = top_hubs(corr_dict, hub_threshold, runs)
    fig = plot_best_match_usage(usage, thresholds) if plot else None

    if verbose:
        print(
            f"Sign check (matches with |r| loadings >= {sign_threshold}, all directed run pairs):"
        )
        print(
            sign_summary.round(2).to_string(index=False) if len(sign_summary) else "  no matches"
        )
        t_i = int(np.argmin(np.abs(np.asarray(thresholds) - hub_threshold)))
        print(
            f"\nBest-match usage at |r| >= {thresholds[t_i]} (mean over directed run pairs): "
            f"{np.nanmean(usage['pct_shared'][:, t_i]):.1f}% of matched factors share their best match; "
            f"a single factor is chosen at most {int(usage['max_times_chosen'][:, t_i].max())} times."
        )
        print(
            f"Factors chosen as best match by >= 2 factors (|r| >= {hub_threshold}): {len(hubs)} "
            "(see 'hubs')."
        )
    return {
        "sign_flips": flips,
        "sign_summary": sign_summary,
        "usage": usage,
        "usage_pairs": usage_pairs,
        "hubs": hubs,
        "figure": fig,
    }
