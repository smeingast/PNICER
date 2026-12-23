import numpy as np
import pytest

from pnicer import Photometry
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
    # 1e9: covariance singular in float64; 1e200: its square overflows
    for h_error in (1e9, 1e200):
        cat = estimate(h_error)
        np.testing.assert_allclose(
            cat.extinction[1:], reference.extinction[1:], atol=1e-10
        )
        np.testing.assert_allclose(cat.variance[1:], reference.variance[1:], rtol=1e-10)
        assert np.isfinite(cat.extinction[0])
