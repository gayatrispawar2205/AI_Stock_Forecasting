"""
statistical_tests.py
-----------------------
Statistical significance testing for comparing forecast accuracy between
models. This is the piece that turns "Model A had lower RMSE than Model B"
(a point estimate that could be noise) into a defensible research claim
("Model A is significantly more accurate than Model B, p < 0.05").

Implements:
    - Diebold-Mariano (1995) test: the standard econometrics test for
      comparing the predictive accuracy of two forecasts. Tests whether
      the *difference* in loss (e.g. squared error) between two models'
      forecasts has a mean significantly different from zero, accounting
      for autocorrelation in the loss differential (important for
      multi-step-ahead forecasts, and good practice even at h=1).
    - Paired t-test and Wilcoxon signed-rank test as simpler/robust
      complements.

References:
    Diebold, F.X. and Mariano, R.S. (1995). "Comparing Predictive
    Accuracy." Journal of Business & Economic Statistics, 13(3), 253-263.
"""

import numpy as np
from scipy import stats


def _autocovariance(d: np.ndarray, lag: int) -> float:
    n = len(d)
    d_mean = d.mean()
    return np.sum((d[:n - lag] - d_mean) * (d[lag:] - d_mean)) / n


def diebold_mariano_test(actual: np.ndarray, pred1: np.ndarray, pred2: np.ndarray,
                          h: int = 1, loss: str = "squared", harvey_correction: bool = True):
    """
    Diebold-Mariano test comparing forecast errors of model 1 vs model 2.

    Parameters
    ----------
    actual : array of true values
    pred1, pred2 : arrays of predictions from model 1 and model 2
    h : forecast horizon (1 for one-step-ahead, as in this project)
    loss : "squared" (MSE-style) or "absolute" (MAE-style) loss function
    harvey_correction : apply the Harvey, Leybourne & Newbold (1997) small
        sample correction, recommended for test set sizes typical of this
        kind of project (tens to low hundreds of observations)

    Returns
    -------
    dict with DM statistic, p-value, and which model is favored
    """
    actual = np.asarray(actual, dtype=float)
    pred1 = np.asarray(pred1, dtype=float)
    pred2 = np.asarray(pred2, dtype=float)
    n = len(actual)

    e1 = actual - pred1
    e2 = actual - pred2

    if loss == "squared":
        l1, l2 = e1 ** 2, e2 ** 2
    elif loss == "absolute":
        l1, l2 = np.abs(e1), np.abs(e2)
    else:
        raise ValueError("loss must be 'squared' or 'absolute'")

    d = l1 - l2  # loss differential; d > 0 means model 1 is worse

    d_mean = d.mean()
    gamma0 = _autocovariance(d, 0)
    var_d = gamma0
    for lag in range(1, h):
        var_d += 2 * _autocovariance(d, lag)
    var_d /= n

    if var_d <= 0:
        # Degenerate case (e.g. identical predictions) — no meaningful test
        return {
            "dm_stat": 0.0, "p_value": 1.0, "n_obs": n,
            "favored_model": "tie (no variance in loss differential)",
            "mean_loss_diff": float(d_mean),
        }

    dm_stat = d_mean / np.sqrt(var_d)

    if harvey_correction:
        correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        dm_stat *= correction

    p_value = 2 * (1 - stats.t.cdf(np.abs(dm_stat), df=n - 1))

    if p_value < 0.05:
        favored = "model_2 (significantly more accurate)" if dm_stat > 0 \
            else "model_1 (significantly more accurate)"
    else:
        favored = "no significant difference"

    return {
        "dm_stat": float(dm_stat),
        "p_value": float(p_value),
        "n_obs": n,
        "favored_model": favored,
        "mean_loss_diff": float(d_mean),
    }


def paired_t_test(errors1: np.ndarray, errors2: np.ndarray) -> dict:
    """Paired t-test on absolute (or squared) errors between two models."""
    stat, p_value = stats.ttest_rel(errors1, errors2)
    return {"t_stat": float(stat), "p_value": float(p_value)}


def wilcoxon_test(errors1: np.ndarray, errors2: np.ndarray) -> dict:
    """Non-parametric alternative to the paired t-test — does not assume
    the loss differential is normally distributed. Useful as a robustness
    check alongside Diebold-Mariano."""
    try:
        stat, p_value = stats.wilcoxon(errors1, errors2)
        return {"wilcoxon_stat": float(stat), "p_value": float(p_value)}
    except ValueError as e:
        return {"wilcoxon_stat": None, "p_value": None, "error": str(e)}


if __name__ == "__main__":
    # Self-test with synthetic data: model 2 deliberately more accurate
    rng = np.random.default_rng(0)
    n = 120
    actual = 100 + np.cumsum(rng.normal(0, 1, n))
    pred1 = actual + rng.normal(0, 2.0, n)   # noisier model
    pred2 = actual + rng.normal(0, 1.0, n)   # more accurate model

    result = diebold_mariano_test(actual, pred1, pred2)
    print("Diebold-Mariano test (synthetic sanity check):")
    for k, v in result.items():
        print(f"  {k}: {v}")
    assert result["p_value"] < 0.10, "Expected a detectable difference in this synthetic setup"
    print("\nSelf-test passed: DM test correctly detects the more accurate synthetic model.")
