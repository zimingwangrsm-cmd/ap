"""Fold-local PCA and nested LightGBM fitting for news-sharing prediction."""

import numpy as np
from lightgbm import LGBMRegressor, early_stopping
from sklearn.decomposition import PCA


MODEL_SEED = 20260914
# (leaves, minimum child samples, L2 penalty), in tie-breaking order.
CANDIDATES = ((31, 50, 0), (15, 100, 10), (31, 50, 1))


def source_pca(embeddings, observed, fit_rows):
    """Fit 14 components per source. Missing sources retain NaN coordinates."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    observed = np.asarray(observed, dtype=bool)
    fit_rows = np.asarray(fit_rows)
    if embeddings.ndim != 3 or embeddings.shape[1] != 3 or observed.shape != embeddings.shape[:2]:
        raise ValueError("Expected embeddings and availability for post, body and image.")
    coordinates = np.full((*observed.shape, 14), np.nan, dtype=np.float32)
    for source in range(3):
        present = observed[:, source]
        values = embeddings[:, source]
        pca = PCA(
            n_components=14, whiten=False, svd_solver="randomized",
            iterated_power=7, n_oversamples=10, power_iteration_normalizer="QR",
            random_state=MODEL_SEED,
        )
        pca.fit(values[fit_rows[present[fit_rows]]])
        coordinates[present, source] = pca.transform(values[present])
    return coordinates.reshape(len(embeddings), 42)


def _regressor(candidate, rounds):
    leaves, minimum, penalty = candidate
    return LGBMRegressor(
        num_leaves=leaves, min_child_samples=minimum, reg_lambda=penalty,
        learning_rate=0.05, max_depth=-1, n_estimators=rounds, n_jobs=4,
        random_state=MODEL_SEED, deterministic=True, force_col_wise=True, verbosity=-1,
    )


def predict_outer_fold(y, train, test, inner_folds, design):
    """Predict one outer fold. design(rows) fits transforms on rows and returns X for all rows."""
    y = np.asarray(y, dtype=np.float64)
    errors = []
    iterations = []
    for candidate in CANDIDATES:
        predictions = np.full(len(y), np.nan)
        selected = []
        for fold in inner_folds:
            x = design(fold.fit)
            model = _regressor(candidate, 1000)
            model.fit(
                x[fold.fit], y[fold.fit], eval_set=[(x[fold.stop], y[fold.stop])],
                eval_metric="rmse", callbacks=[early_stopping(50, verbose=False)],
            )
            rounds = model.best_iteration_ or 1000
            selected.append(rounds)
            x = design(fold.train)
            refit = _regressor(candidate, rounds).fit(x[fold.train], y[fold.train])
            predictions[fold.validation] = refit.predict(x[fold.validation])
        errors.append(np.sqrt(np.mean((predictions[train] - y[train]) ** 2)))
        iterations.append(int(np.median(selected)))

    if not np.isfinite(errors).all():
        raise ValueError("Inner validation predictions are incomplete.")
    best = next(i for i, error in enumerate(errors) if error <= min(errors) + 1e-8)
    x = design(train)
    model = _regressor(CANDIDATES[best], iterations[best]).fit(x[train], y[train])
    return model.predict(x[test])
