"""The NICER extinction estimator (Lombardi & Alves 2001).

Closed-form generalization of the color-excess technique: the intrinsic color
distribution of the control field is described by its mean and covariance;
each source's extinction is the minimum-variance unbiased combination of its
color excesses (Eqs. 12-13 of the paper). Missing measurements are handled
exactly by projecting the problem onto each source's observed color subspace
(the sigma -> infinity limit of the down-weighting used in legacy PNICER).
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np

from pnicer.linalg import batched_cholesky, solve_lower, solve_upper
from pnicer.photometry import check_band_order, covered_groups, stack_projections

if TYPE_CHECKING:
    from pnicer.catalog import ExtinctionCatalog
    from pnicer.photometry import _ColorSpaceBase

__all__ = ["control_field_statistics", "deconvolved_control_statistics", "nicer"]


def control_field_statistics(
    control: _ColorSpaceBase,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of the control-field colors.

    Matches the legacy implementation based on masked-array statistics
    (`numpy.ma.cov`): each color is centered on the mean of all its own
    measurements, and the products of two colors are averaged over the sources
    that have both. Such a covariance need not be positive definite when the
    colors come from different sources; its eigenvalues are then raised to at
    least 1e-6 of the largest one, which also changes the variances. Pairs of
    colors without common sources count as uncorrelated.

    Returns
    -------
    color0 : ndarray, shape (D,)
        NaN for colors the control field does not measure.
    cov : ndarray, shape (D, D)
        NaN in the rows and columns of these colors.
    """
    colors = control.raw_colors  # (N, D), NaN = missing value
    colors[~np.isfinite(colors)] = np.nan
    measured = np.isfinite(colors).sum(axis=0) > 1
    color0 = np.full(colors.shape[1], np.nan)
    cov = np.full((colors.shape[1], colors.shape[1]), np.nan)
    if not measured.any():
        raise ValueError("The control field has no color measurements")
    color0[measured] = np.nanmean(colors[:, measured], axis=0)
    masked = np.ma.masked_invalid(colors[:, measured].T)
    sample = np.atleast_2d(np.ma.filled(np.ma.cov(masked), 0.0))

    eigval, eigvec = np.linalg.eigh(sample)
    floor = 1e-6 * eigval[-1]
    if eigval[0] < -1e-12 * abs(eigval[-1]):
        warnings.warn(
            "The pairwise control-field covariance is not positive definite; "
            "raising its smallest eigenvalues",
            RuntimeWarning,
            stacklevel=3,
        )
        sample = (eigvec * np.maximum(eigval, floor)) @ eigvec.T
    cov[np.ix_(measured, measured)] = sample
    return color0, cov


def deconvolved_control_statistics(
    control: _ColorSpaceBase,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and intrinsic covariance of the control-field colors.

    Maximum-likelihood single Gaussian, deconvolved from the measurement
    errors of each source (extreme deconvolution with one component). Unlike
    `control_field_statistics`, this uses only measurements with a valid
    error, removes the noise from the covariance, combines incomplete sources
    consistently, and always gives a positive definite matrix. The mean
    weights sources by their total variance, so it differs from the sample
    mean when color depends on the photometric error.

    The values are arbitrary along directions that the control field does not
    constrain: colors it never measures, and the covariance of colors that it
    only measures for different sources. `nicer` leaves out the science
    sources that need them; see `pnicer.photometry.covered_groups`.

    Returns
    -------
    color0 : ndarray, shape (D,)
    cov : ndarray, shape (D, D)
    """
    from pnicer.xd import fit_xd

    result = fit_xd(
        control.pattern_groups(min_dim=1),
        n_dim=control.n_colors,
        n_sources=control.n_sources,
        n_components=1,
        random_state=0,
        tol=1e-10,
        max_iter=5000,
    )
    if not result.converged:
        warnings.warn(
            "Extreme deconvolution of the control field did not converge",
            RuntimeWarning,
            stacklevel=3,
        )
    return result.means[0], result.covariances[0]


def _check_basis(science: _ColorSpaceBase, control: _ColorSpaceBase) -> None:
    """Require the same color axes in the science and control fields."""
    if control.n_colors != science.n_colors:
        raise ValueError("Science and control color spaces differ")
    check_band_order(science, getattr(control, "band_names", None), "control field")
    if science.color_names != control.color_names:
        if set(science.color_names) == set(control.color_names):
            # Axes are misaligned and the result would be silently wrong
            raise ValueError(
                f"Science color order {science.color_names} does not match the "
                f"control field's {control.color_names}"
            )
        warnings.warn(
            f"Science colors {science.color_names} differ from control colors "
            f"{control.color_names}",
            UserWarning,
            stacklevel=4,
        )


def nicer(
    science: _ColorSpaceBase,
    control: _ColorSpaceBase | None = None,
    *,
    color0: np.ndarray | None = None,
    color0_cov: np.ndarray | None = None,
    min_dim: int = 1,
    control_method: str = "sample",
) -> ExtinctionCatalog:
    """Compute NICER extinction estimates for a science field.

    Parameters
    ----------
    science : Photometry or Colors
        Science-field data.
    control : Photometry or Colors, optional
        Extinction-free control field with the same color basis.
    color0 : ndarray, optional
        Intrinsic colors, shape (D,); alternative to a control field.
    color0_cov : ndarray, optional
        Intrinsic color covariance, shape (D, D), or variances, shape (D,);
        zero if omitted.
    min_dim : int
        Minimum number of observed colors required per source.
    control_method : str
        Intrinsic colors from the control field: "sample" (see
        `control_field_statistics`) or "deconvolved" (see
        `deconvolved_control_statistics`).

    Sources that use a color without control statistics get no estimate
    (NaN), even if their other colors have them. For "deconvolved", this
    includes combinations of colors that no control source covers.

    Returns
    -------
    ExtinctionCatalog
    """
    from pnicer.catalog import ExtinctionCatalog

    if control_method not in ("sample", "deconvolved"):
        raise ValueError("control_method must be 'sample' or 'deconvolved'")
    ndim = science.n_colors
    control_projections = None
    if control is not None:
        _check_basis(science, control)
        if control_method == "sample":
            intrinsic_mean, intrinsic_cov = control_field_statistics(control)
        else:
            intrinsic_mean, intrinsic_cov = deconvolved_control_statistics(control)
            control_projections = stack_projections(control.pattern_groups())
    elif color0 is not None:
        intrinsic_mean = np.asarray(color0, dtype=np.float64).ravel()
        if intrinsic_mean.size != ndim:
            raise ValueError(f"color0 must have {ndim} entries")
        if color0_cov is None:
            intrinsic_cov = np.zeros((ndim, ndim))
        else:
            intrinsic_cov = np.asarray(color0_cov, dtype=np.float64)
            if intrinsic_cov.shape not in ((ndim,), (ndim, ndim)):
                raise ValueError(
                    f"color0_cov must have shape ({ndim},) or ({ndim}, {ndim})"
                )
            if intrinsic_cov.ndim == 1:
                # 1-d input holds diagonal *variances* (documented semantics)
                intrinsic_cov = np.diag(intrinsic_cov)
    else:
        raise ValueError("Either a control field or intrinsic colors are required")

    if min_dim < 1:
        raise ValueError("min_dim must be at least 1")
    if min_dim > ndim:
        raise ValueError(f"Cannot require more than {ndim} colors")

    k_full = science.reddening_vector
    extinction = np.full(science.n_sources, np.nan)
    variance = np.full(science.n_sources, np.nan)

    # Colors without control statistics must not turn the others into NaN
    # through 0 * NaN in the projections
    unavailable = ~np.isfinite(intrinsic_mean)
    intrinsic_mean = np.where(unavailable, 0.0, intrinsic_mean)
    intrinsic_cov = np.where(
        unavailable[:, None] | unavailable[None, :], 0.0, intrinsic_cov
    )

    for group in covered_groups(science, control_projections, min_dim, stacklevel=4):
        proj = group.projection
        if np.any(proj[:, unavailable] != 0):
            continue  # no estimate without control statistics
        k = proj @ k_full
        # Total covariance per source: projected intrinsic + measurement
        cov = proj @ intrinsic_cov @ proj.T + group.covariances
        # b = C^-1 k / (k^T C^-1 k); A = b . (c - c0); Var = 1 / (k^T C^-1 k)
        chol = batched_cholesky(cov)
        rhs = np.broadcast_to(k, group.colors.shape)
        upper = solve_upper(chol, solve_lower(chol, rhs))  # (n, d)
        lower = upper @ k  # (n,)
        lower[lower <= 1e-30] = np.nan  # no reddening in the observed colors
        deviation = group.colors - proj @ intrinsic_mean
        with np.errstate(divide="ignore", invalid="ignore"):
            extinction[group.indices] = np.sum(upper * deviation, axis=-1) / lower
            variance[group.indices] = 1.0 / lower

    return ExtinctionCatalog(
        extinction=extinction,
        variance=variance,
        coordinates=science.coordinates,
        extinction_vector=getattr(science, "extinction_vector", None),
    )
