import numpy as np
import pytest

from pnicer import Colors, IntrinsicColorModel, Photometry
from pnicer.linalg import batched_cholesky

EXTINCTION = {"J": 2.5, "H": 1.55, "Ks": 1.0}


@pytest.mark.parametrize("dim", [2, 10])
def test_jitter_only_touches_failing_matrix(rng, dim):
    """One singular, huge matrix must not regularize its neighbors."""
    root = rng.normal(size=(6, dim, 2 * dim))
    stack = 0.01 * root @ np.swapaxes(root, 1, 2)
    expected = np.linalg.cholesky(stack)
    stack[3] = 1e18  # rank one
    chol = batched_cholesky(stack)
    good = np.arange(6) != 3
    np.testing.assert_allclose(chol[good], expected[good], rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(chol[3] @ chol[3].T, stack[3], rtol=1e-3)


def test_unrecoverable_matrix_raises():
    stack = np.array([np.eye(2), -np.eye(2)])
    with pytest.raises(np.linalg.LinAlgError, match="1 covariance"):
        batched_cholesky(stack)


def test_posteriors_unaffected_by_extreme_source(rng):
    """Extinctions must not depend on another source of the same chunk."""
    n = 200
    mags = {
        "J": rng.normal(15.0, 0.2, n),
        "H": rng.normal(14.4, 0.2, n),
        "Ks": rng.normal(14.2, 0.2, n),
    }
    errs = {b: np.full(n, 0.05) for b in mags}

    def estimate(h_error):
        errors = {b: e.copy() for b, e in errs.items()}
        errors["H"][0] = h_error
        science = Photometry(mags, errors, EXTINCTION)
        return model.posterior(science).discretize()

    control = Photometry(mags, errs, EXTINCTION)
    model = control.fit_intrinsic_colors(
        n_components=1, random_state=0, completeness=None
    )
    reference = estimate(0.05)
    # Largest valid error; placeholders, of which 1e200 overflows when squared
    for h_error in (1e3, 1e9, 1e200):
        cat = estimate(h_error)
        np.testing.assert_allclose(
            cat.extinction[1:], reference.extinction[1:], atol=1e-10
        )
        np.testing.assert_allclose(cat.variance[1:], reference.variance[1:], rtol=1e-10)


@pytest.mark.parametrize("h_error", [np.nan, 100.0, 999.0, 1e9, 1e200])
def test_uninformative_middle_band(h_error):
    """A useless H error leaves J - Ks, whose error does not contain H."""
    science = Photometry(
        {"J": np.array([16.5]), "H": np.array([15.0]), "Ks": np.array([14.0])},
        {"J": np.array([0.05]), "H": np.array([h_error]), "Ks": np.array([0.05])},
        EXTINCTION,
    )
    color0, cov = np.array([0.6, 0.2]), np.array([[0.010, 0.002], [0.002, 0.004]])
    model = IntrinsicColorModel(
        np.ones(1), color0[None], cov[None], science.color_names, [0.95, 0.55]
    )
    extinction = (2.5 - color0.sum()) / 1.5
    noise = (0.05**2 + 0.05**2) / 1.5**2
    for cat, intrinsic in (
        (science.nicer(color0=color0), 0.0),
        (science.nicer(color0=color0, color0_cov=cov), cov.sum() / 1.5**2),
        (model.posterior(science).discretize(), cov.sum() / 1.5**2),
    ):
        np.testing.assert_allclose(cat.extinction, extinction, rtol=2e-6)
        np.testing.assert_allclose(cat.variance, noise + intrinsic, rtol=2e-6)


def test_color_errors_above_limit_are_missing():
    errors = {"a": np.array([999.0, 1001.0]), "b": np.array([0.1, 0.1])}
    colors = Colors(dict.fromkeys("ab", np.ones(2)), errors, {"a": 1.0, "b": 0.5})
    np.testing.assert_array_equal(np.isfinite(colors.colors[:, 0]), [True, False])
