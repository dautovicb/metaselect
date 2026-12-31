"""Training-only recommendations for labeled uploads."""
from multiprocessing import TimeoutError as WorkerTimeout
from threading import Lock

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.cluster.hierarchy import DisjointSet
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from threadpoolctl import threadpool_limits

from .benchmark import ALGORITHMS
from .columns import finite_numbers, split_columns
from .pipelines import build_pipeline
from .pipelines.preprocessing import category_tokens, preprocessing

SEEDS = (17, 43, 89)
EXPANDED_SEEDS = (211, 307)
# joblib tears down the shared worker pool when one validation times out.
_validation_lock = Lock()


def check_target(X, y):
    """Block individual or joint codes that reproduce every training class exactly."""
    labels, classes = pd.factorize(y)
    first = np.flatnonzero(~y.duplicated())
    codes = {}
    for name, column in X.items():
        values, levels = pd.factorize(column, use_na_sentinel=False)
        if 1 < len(levels) <= len(classes) and np.array_equal(values[first][labels], values):
            codes[name] = values[first]
    if codes and len(pd.DataFrame(codes).drop_duplicates()) == len(classes):
        raise ValueError(f"Remove features that encode the target: {', '.join(map(str, codes))}")


def _profiles(X, categorical):
    """Refine exact groups in blocks so wide tables need no full copy."""
    numeric, cat = split_columns(X, categorical)
    profiles = np.zeros(len(X), dtype=int)
    # Trees see numbers at float32 precision. No fitted transform sees the holdout.
    for columns, is_category in ((numeric, False), (cat, True)):
        for start in range(0, len(columns), 32):
            block = X.iloc[:, columns[start:start + 32]]
            keys = category_tokens(block) if is_category else finite_numbers(block).astype("float32")
            groups = keys.groupby([profiles, *keys], sort=False, dropna=False, observed=True)
            profiles = groups.ngroup().to_numpy()
            if groups.ngroups == len(X):
                return profiles  # More columns cannot merge distinct profiles.
    return profiles


def _imputation_groups(X, categorical):
    """Link potential median matches without fitting an imputer on unsplit data."""
    numeric, _ = split_columns(X, categorical)
    incomplete = []
    for start in range(0, len(numeric), 32):
        columns = numeric[start:start + 32]
        mask = ~np.isfinite(X.iloc[:, columns].to_numpy(dtype=float, na_value=np.nan))
        incomplete.extend(X.columns[columns][mask.any(axis=0)])
    if not incomplete:
        return _profiles(X, categorical)

    # conflicting observations rule out a match under any training median.
    buckets = _profiles(X.drop(columns=incomplete), categorical)
    if len(np.unique(buckets)) == len(X):
        return buckets
    profiles = _profiles(X, categorical)
    _, first = np.unique(profiles, return_index=True)
    keys = buckets[first]
    if len(np.unique(keys)) == len(first):
        return profiles
    values = finite_numbers(X[incomplete].iloc[first]).to_numpy(dtype="float32")
    # a match must be missing every field where this profile has a unique value.
    missing = np.isnan(values).sum(axis=1)
    max_missing = missing.max()
    unique = np.zeros(len(first), dtype=int)
    for col in values.T:
        unique += ~np.isnan(col) & ~pd.Series(col).duplicated(keep=False).to_numpy()
        if unique.min() > max_missing:
            return profiles
    ordered = np.argsort(keys)
    ends = np.bincount(keys).cumsum()
    starts = np.r_[0, ends[:-1]]
    links = DisjointSet(range(len(first)))
    for i in np.flatnonzero((missing > 0) & (unique <= max_missing)):
        key = keys[i]
        candidates = ordered[starts[key]:ends[key]]
        for col in np.flatnonzero(~np.isnan(values[i])):
            observed = values[candidates, col]
            candidates = candidates[np.isnan(observed) | (observed == values[i, col])]
            if len(candidates) == 1:
                break
        for j in candidates:
            links.merge(i, j)
    # matches through different missing columns can link rows transitively.
    components = np.array([links[i] for i in range(len(first))])
    return pd.factorize(components[profiles])[0]


def groups(X, categorical, ids=None):
    """Keep copies together, including links between different IDs via identical rows."""
    profiles = _imputation_groups(X, categorical)
    if ids is None:
        return profiles
    ids = ids.astype("string").str.strip().str.normalize("NFC")
    if not ids.index.equals(X.index) or ids.isna().any() or ids.eq("").any():
        raise ValueError("Every labeled row needs a group ID.")
    # Bipartite graph of profiles and IDs. Connected chains share a fold.
    entities = pd.factorize(ids)[0] + len(X)
    graph = coo_matrix((np.ones(len(X)), (profiles, entities)), shape=(2 * len(X),) * 2)
    return connected_components(graph, directed=False)[1][profiles]


def group_folds(y, links, folds, seed):
    unique, first, inverse = np.unique(links, return_index=True, return_inverse=True)
    n = len(unique)
    if n < folds:
        raise ValueError(f"Need at least {folds} independent groups for this split.")
    # a few duplicates should not force a greedy search for every singleton.
    if n >= 0.99 * len(y):
        splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
        splits = splitter.split(first, np.asarray(y)[first])
        return ((np.flatnonzero(np.isin(inverse, train)), np.flatnonzero(np.isin(inverse, test)))
                for train, test in splits)
    strategy = GroupKFold if n > 10_000 else StratifiedGroupKFold
    return strategy(folds, shuffle=True, random_state=seed).split(y, y, links)


def sample(labels, limit, seed):
    """Reserve up to three rows per class, then allocate proportionally."""
    if len(labels) <= limit:
        return np.arange(len(labels))
    counts = np.bincount(labels)
    base = np.minimum(counts, 3)
    if base.sum() > limit:
        raise ValueError("Too many classes for the validation budget.")
    available = counts - base
    extra, remainder = np.divmod(available * (limit - base.sum()), available.sum())
    sizes = base + extra
    sizes[np.argsort(-remainder, kind="stable")[:limit - sizes.sum()]] += 1
    rng = np.random.default_rng(seed)
    classes = np.split(np.argsort(labels, kind="stable"), counts.cumsum()[:-1])
    return np.sort(np.concatenate([rng.choice(g, n, replace=False)
                                   for g, n in zip(classes, sizes, strict=True)]))


def conservative(scores):
    """Discard the repeat furthest from the median profile, then take the lower scores."""
    center = np.median(scores, axis=0)
    distance = np.abs(scores - center).mean(axis=1)
    keep = np.argsort(distance, kind="stable")[:2]
    return scores[keep].min(axis=0)


def _sample_rows(X, labels, links, seed, expanded):
    cap = min(5000, max(300, 1_200_000 // X.shape[1])) * (2 if expanded else 1)
    pos = sample(labels, cap, seed)
    return X.iloc[pos], labels[pos], links[pos]


def repeat(X, labels, categorical, links, seed, *, expanded=False, algorithms=ALGORITHMS):
    """Score selected candidates on identical held-out rows in each fold."""
    rows = _sample_rows(X, labels, links, seed, expanded)
    return _fold_scores(*rows, categorical, seed, expanded, algorithms)


def _fold_scores(X, y, links, categorical, seed, expanded, algorithms):
    folds = 5 if expanded else 3
    if len(np.unique(links)) == len(y):
        splits = StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y)
    else:
        splits = group_folds(y, links, folds, seed)
    numeric, cat = split_columns(X, categorical)
    guesses = np.empty((len(algorithms), len(y)), dtype=int)
    for fit, held in splits:
        train = X.iloc[fit]
        values, codes = np.unique(y[fit], return_inverse=True)
        classes = len(values)
        if len(fit) < 5 or not len(held) or classes < 2:
            raise ValueError("Too few independent training rows or classes. Try Estimate only.")
        width = len(numeric) + category_tokens(train.iloc[:, cat]).nunique().sum()
        if len(X) * width > 12_000_000:
            raise MemoryError("Validation matrix too large. Remove high-cardinality fields.")
        rounds = 25 if width * classes > 1500 or classes > 30 else 100
        # Share only within this fold. Adjacent candidates use the same scaling.
        scale = None
        for i, name in enumerate(algorithms):
            config = {"n_estimators": rounds} if name in ("random_forest", "xgboost") else None
            candidate = build_pipeline(name, config, categorical)
            if scale != candidate.scale:
                scale = candidate.scale
                prepare = preprocessing(train, categorical, scale)
                features = prepare.fit_transform(train, codes)
                queries = prepare.transform(X.iloc[held])
            model = candidate.configured_estimator(classes)
            model.fit(features, codes)
            # A grouped training fold may be missing an intermediate class.
            guesses[i, held] = values[model.predict(queries)]
    return [f1_score(y, pred, average="macro", zero_division=0) for pred in guesses]


def repeat_scores(X, y, categorical, ids=None, *, expanded=False, timeout=None,
                  algorithms=ALGORITHMS, seeds=None):
    """Only pass the outer training partition. All candidates share each validation fold."""
    if not X.index.equals(y.index) or y.isna().any():
        raise ValueError("Expected aligned training rows with known labels.")
    labels = np.unique(y, return_inverse=True)[1]
    links = groups(X, categorical, ids)
    if seeds is None:
        seeds = EXPANDED_SEEDS if expanded else SEEDS
    # offline evaluations already parallelize across studies.
    if timeout is None:
        with threadpool_limits(limits=1):
            return np.array([repeat(X, labels, categorical, links, seed, expanded=expanded,
                                    algorithms=algorithms) for seed in seeds])

    # sample before dispatch so workers never receive copies of a large upload.
    jobs = (delayed(_fold_scores)(*_sample_rows(X, labels, links, seed, expanded),
                                  categorical, seed, expanded, algorithms) for seed in seeds)
    try:
        with _validation_lock, parallel_config(backend="loky", inner_max_num_threads=1):
            return np.array(Parallel(n_jobs=3, timeout=timeout, idle_worker_timeout=60)(jobs))
    except WorkerTimeout as exc:
        raise TimeoutError(f"Validation exceeded {timeout} seconds.") from exc


def scores(X, y, categorical, ids=None):
    """Aggregate the training repeats for callers that only need the ranking."""
    return conservative(repeat_scores(X, y, categorical, ids))
