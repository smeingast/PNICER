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
from pnicer.photometry import (
    _fill_masked,
    check_band_order,
    covered_groups,
    row_spaces,
    stack_projections,
)

if TYPE_CHECKING:
    from pnicer.catalog import ExtinctionCatalog
    from pnicer.photometry import _ColorSpaceBase

__all__ = ["control_field_statistics", "deconvolved_control_statistics", "nicer"]


def control_field_statistics(
    control: _ColorSpaceBase,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of the observed control-field colors.

    Only measurements with a valid error are used; the errors themselves do
    not enter. Each color is centered on the mean of all its own measurements,
    and the products of two colors are averaged over the sources that have
    both (`numpy.ma.cov`, as in the legacy implementation). Such a covariance
    need not be positive definite when the colors come from different sources;
    its eigenvalues are then raised to at least 1e-6 of the largest one, which
    also changes the variances. Pairs of colors without common sources count
    as uncorrelated.

    Versions before 2.2 also used magnitudes and colors without a valid error,
    for instance detection limits. To reproduce their results, replace all
    errors of the control field by a valid placeholder such as 1 mag.

    Returns
    -------
    color0 : ndarray, shape (D,)
        NaN for colors the control field does not measure.
    cov : ndarray, shape (D, D)
        NaN in the rows and columns of these colors.
    """
    colors = control.colors  # (N, D), NaN = missing
    measured = np.isfinite(colors).sum(axis=0) > 1
    color0 = np.full(colors.shape[1], np.nan)
    cov = np.full((colors.shape[1], colors.shape[1]), np.nan)
    if not measured.any():
        raise ValueError(
            "The control field has no color measurements with valid errors"
        )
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
    `control_field_statistics`, this removes the noise from the covariance,
    combines incomplete sources consistently, and always gives a positive
    definite matrix. The mean weights sources by their total variance, so it
    differs from the sample mean when color depends on the photometric error.

    Returns
    -------
    color0 : ndarray, shape (D,)
        NaN for colors that no control source measures. For magnitudes, this
        includes both colors next to a band that is always missing. The
        combined color across the gap is only available from `nicer` with
        ``control_method="deconvolved"``.
    cov : ndarray, shape (D, D)
        NaN for these colors, and between colors that are only measured for
        different sources.
    """
    mean, cov, projections = _deconvolved_fit(control)
    # The criterion of `pnicer.photometry.covered_groups` for each single color
    identity = np.eye(mean.size)
    measured = np.isclose(row_spaces(projections), identity).all(axis=1)  # (n, D)
    together = (measured[:, :, None] & measured[:, None, :]).any(axis=0)
    mean = np.where(measured.any(axis=0), mean, np.nan)
    return mean, np.where(together, cov, np.nan)


def _deconvolved_fit(
    control: _ColorSpaceBase,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, covariance, and `stack_projections` of the control field.

    The values are arbitrary along directions that the control field does not
    constrain; use them only for the groups given by `covered_groups`.
    """
    from pnicer.xd import fit_xd

    groups = control.pattern_groups(min_dim=1)
    result = fit_xd(
        groups,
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
    return result.means[0], result.covariances[0], stack_projections(groups)


def _check_color0_cov(cov, ndim: int) -> np.ndarray:
    """Validate a user-supplied intrinsic covariance, shape (D, D).

    NaN marks unknown entries.
    """
    cov = np.asarray(_fill_masked(cov), dtype=np.float64)
    if cov.shape not in ((ndim,), (ndim, ndim)):
        raise ValueError(f"color0_cov must have shape ({ndim},) or ({ndim}, {ndim})")
    if cov.ndim == 1:
        # 1-d input holds diagonal *variances* (documented semantics)
        cov = np.diag(cov)
    finite = np.where(np.isfinite(cov), cov, np.nan)
    with np.errstate(invalid="ignore"):
        if np.any(np.diag(finite) < 0):
            raise ValueError("color0_cov must not have negative variances")
        difference = np.abs(finite - finite.T)
        if np.any(difference > 1e-8 * np.nanmax(np.abs(finite), initial=0.0)):
            raise ValueError("color0_cov must be symmetric")
    return cov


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
        zero if omitted. Must be symmetric without negative variances. NaN,
        here and in `color0`, marks unknown values.
    min_dim : int
        Minimum number of observed colors required per source.
    control_method : str
        Intrinsic colors from the control field: "sample" (see
        `control_field_statistics`) or "deconvolved" (see
        `deconvolved_control_statistics`).

    Sources that use a color, or a pair of colors, without control statistics
    get no estimate (NaN), even if their other colors have them. For
    "deconvolved", this includes combinations of colors that no control source
    covers.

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
            intrinsic_mean, intrinsic_cov, control_projections = _deconvolved_fit(
                control
            )
    elif color0 is not None:
        intrinsic_mean = np.asarray(_fill_masked(color0), dtype=np.float64).ravel()
        if intrinsic_mean.size != ndim:
            raise ValueError(f"color0 must have {ndim} entries")
        if color0_cov is None:
            intrinsic_cov = np.zeros((ndim, ndim))
        else:
            intrinsic_cov = _check_color0_cov(color0_cov, ndim)
    else:
        raise ValueError("Either a control field or intrinsic colors are required")

    if min_dim < 1:
        raise ValueError("min_dim must be at least 1")
    if min_dim > ndim:
        raise ValueError(f"Cannot require more than {ndim} colors")

    k_full = science.reddening_vector
    extinction = np.full(science.n_sources, np.nan)
    variance = np.full(science.n_sources, np.nan)

    # Unknown statistics must not turn the other colors into NaN through
    # 0 * NaN in the projections
    unknown_mean = ~np.isfinite(intrinsic_mean)
    unknown_cov = ~np.isfinite(intrinsic_cov)
    intrinsic_mean = np.where(unknown_mean, 0.0, intrinsic_mean)
    intrinsic_cov = np.where(unknown_cov, 0.0, intrinsic_cov)

    for group in covered_groups(science, control_projections, min_dim, stacklevel=4):
        proj = group.projection
        used = np.any(proj != 0, axis=0)
        if unknown_mean[used].any() or unknown_cov[np.ix_(used, used)].any():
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
