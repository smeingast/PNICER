"""Extinction map construction (NICER-style smoothing, optional NICEST).

Point estimates are smoothed onto a WCS pixel grid with a spatial kernel and
inverse-variance weighting (Lombardi & Alves 2001; Lombardi 2018 Eq. 39). The
optional NICEST correction (Lombardi 2009) counteracts the bias from
unresolved substructure and foreground contamination. The pixel aggregation
math replicates the legacy PNICER implementation, including the NICEST bias
correction and, by default, its 3-sigma clipping. The NICEST variance is the
first-order propagation of the estimator; the legacy form did not reduce to
the NICER variance for alpha -> 0 and overestimated the map errors.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree

from pnicer.wcsgrid import data2grid, distance_sky, header2grid, unit_vectors

if TYPE_CHECKING:
    from astropy.units import Quantity
    from astropy.wcs import WCS

    from pnicer.catalog import ExtinctionCatalog

__all__ = ["ExtinctionMap", "build_map"]

_KERNEL_METRICS = ("gaussian", "epanechnikov", "triangular", "uniform")
_METRICS = (*_KERNEL_METRICS, "average", "median")
_STD2FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))
_MAD2STD = 1.4826
_BLOCK_SIZE = 1 << 14  # pixels per neighbor search
_MAX_PAIRS = 5_000_000  # pixel-source pairs held in memory (~250 bytes each)


def _kernel_weights(distances: np.ndarray, metric: str, bandwidth: float):
    """Spatial kernel weights, normalized like the legacy implementation.

    The normalization is the 1-d integral of the kernel profile (over the
    legacy integration range of 200 deg for the flat metrics).
    """
    u = distances / bandwidth
    if metric in ("uniform", "average", "median"):
        return np.ones_like(u) / 199.99
    if metric == "gaussian":
        return np.exp(-0.5 * u**2) / (np.sqrt(2.0 * np.pi) * bandwidth)
    if metric == "epanechnikov":
        return np.maximum(1.0 - u**2, 0.0) / (4.0 / 3.0 * bandwidth)
    if metric == "triangular":
        return np.maximum(1.0 - np.abs(u), 0.0) / bandwidth
    raise ValueError(f"Metric '{metric}' not implemented")


def _search_radius(metric: str, bandwidth: float) -> float:
    """Radius (degrees) within which sources contribute to a pixel.

    The compact kernels end at one bandwidth; the Gaussian is truncated at 3.
    The flat metrics are defined by this radius (legacy conventions).
    """
    if metric in ("average", "median"):
        return bandwidth / 2
    if metric in ("epanechnikov", "triangular"):
        return bandwidth
    return 3 * bandwidth


def _kernel_area(metric: str, bandwidth: float) -> float:
    """Integral of the unnormalized kernel over its support, in deg^2.

    Flat-sky closed forms; the Gaussian includes the truncation.
    """
    r_mask = _search_radius(metric, bandwidth)
    if metric == "gaussian":
        u2 = (r_mask / bandwidth) ** 2
        return 2.0 * np.pi * bandwidth**2 * (1.0 - np.exp(-0.5 * u2))
    if metric == "epanechnikov":
        return 0.5 * np.pi * bandwidth**2
    if metric == "triangular":
        return np.pi * bandwidth**2 / 3.0
    return np.pi * r_mask**2


def _pixel_sums(values: np.ndarray, pixel_idx: np.ndarray, n_pixels: int):
    """Sum `values` per pixel, treating NaN as absent."""
    good = np.isfinite(values)
    # Cast: bincount returns int64 for empty weight arrays
    return np.bincount(
        pixel_idx[good], weights=values[good], minlength=n_pixels
    ).astype(np.float64)


def _pixel_counts(mask: np.ndarray, pixel_idx: np.ndarray, n_pixels: int):
    return np.bincount(pixel_idx[mask], minlength=n_pixels)


def _pixel_std(values, pixel_idx, n_pixels):
    """Unweighted standard deviation of the finite `values` per pixel.

    Two passes (deviations from the pixel mean): the difference of the raw
    moments loses all digits when the scatter is small.
    """
    num = _pixel_counts(np.isfinite(values), pixel_idx, n_pixels)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = _pixel_sums(values, pixel_idx, n_pixels) / num
        dev2 = (values - mean[pixel_idx]) ** 2
        return np.sqrt(_pixel_sums(dev2, pixel_idx, n_pixels) / num)


def _pixel_median(values, weights, pixel_idx, n_pixels):
    """Weighted median of `values` per pixel; NaN for pixels without weight."""
    good = np.isfinite(values) & (weights > 0)
    pix, values, weights = pixel_idx[good], values[good], weights[good]
    order = np.lexsort((values, pix))
    pix, values = pix[order], values[order]
    total = _pixel_sums(weights, pix, n_pixels)
    bounds = np.searchsorted(pix, np.arange(n_pixels + 1))
    filled = bounds[1:] > bounds[:-1]
    # Cumulative weight in units of the pixel total: runs from p to p + 1 for
    # the p-th filled pixel
    cumulative = np.cumsum(weights[order] / total[pix])
    half = np.arange(filled.sum()) + 0.5
    first, last = bounds[:-1][filled], bounds[1:][filled] - 1
    # The two central values coincide unless the weight splits evenly
    lower = np.clip(np.searchsorted(cumulative, half - 1e-9), first, last)
    upper = np.clip(np.searchsorted(cumulative, half + 1e-9), first, last)
    median = np.full(n_pixels, np.nan)
    median[filled] = 0.5 * (values[lower] + values[upper])
    return median


def _clip(ext, var, weights, pixel_idx, n_pixels, *, clip, clip_sigma, clip_side):
    """Mask of sources rejected as outliers of their pixel.

    See `ExtinctionCatalog.build_map` for the methods. `weights` are the
    weights of the central value: kernel and inverse variance for "legacy",
    kernel only for "robust".
    """
    if clip is None:
        return np.zeros(ext.size, dtype=bool)
    if clip == "legacy":
        with np.errstate(divide="ignore", invalid="ignore"):
            center = _pixel_sums(weights * ext, pixel_idx, n_pixels) / _pixel_sums(
                weights, pixel_idx, n_pixels
            )
        limit = clip_sigma * _pixel_std(ext, pixel_idx, n_pixels)[pixel_idx]
    else:
        center = _pixel_median(ext, weights, pixel_idx, n_pixels)
        mad = _pixel_median(
            np.abs(ext - center[pixel_idx]), weights, pixel_idx, n_pixels
        )
        # Scatter in excess of the typical error, plus each source's own error
        var = np.where(_usable(ext, var), var, 0.0)
        typical = _pixel_median(var, weights, pixel_idx, n_pixels)
        excess = np.maximum((_MAD2STD * mad) ** 2 - typical, 0.0)
        limit = clip_sigma * np.sqrt(excess[pixel_idx] + var)
    center = center[pixel_idx]
    outside = _outside(ext, center, limit)
    with np.errstate(invalid="ignore"):
        if clip_side == "low":
            outside &= ext < center
        elif clip_side == "high":
            outside &= ext > center
    return outside


def _outside(values, center, limit):
    """Whether |values - center| exceeds `limit` beyond roundoff.

    Without the tolerance, pixels with a single source or with identical
    values (zero scatter) lose sources to the last digit of the mean.
    """
    with np.errstate(invalid="ignore"):
        return np.abs(values - center) > limit + 1e-10 * (1.0 + np.abs(center))


def _pixel_blocks(tree, positions, radius, pixels):
    """Split `pixels` into blocks of at most `_MAX_PAIRS` neighbors.

    Pixels with more neighbors than that form their own block.
    """
    for start in range(0, pixels.size, _BLOCK_SIZE):
        block = pixels[start : start + _BLOCK_SIZE]
        counts = tree.query_ball_point(
            positions[block], r=radius, workers=-1, return_length=True
        )
        first = 0
        total = 0
        for i, count in enumerate(counts.tolist()):
            if total + count > _MAX_PAIRS and i > first:
                yield block[first:i]
                first, total = i, 0
            total += count
        yield block[first:]


def build_map(
    catalog: ExtinctionCatalog,
    bandwidth: float | Quantity,
    *,
    metric: str = "gaussian",
    sampling: int = 2,
    use_fwhm: bool = False,
    nicest: bool = False,
    alpha: float = 1 / 3,
    nicest_k: float = 1.0,
    clip: str | None = "legacy",
    clip_sigma: float = 3.0,
    clip_side: str | None = None,
    header: fits.Header | WCS | None = None,
    **kwargs,
) -> ExtinctionMap:
    """Build a smoothed extinction map from an `ExtinctionCatalog`.

    See `ExtinctionCatalog.build_map` for the parameter description.
    """
    from astropy.units import Quantity, deg

    if isinstance(bandwidth, Quantity):
        bandwidth = float(bandwidth.to_value(deg))
    if metric not in _METRICS:
        raise ValueError(f"Metric must be one of {_METRICS}")
    try:
        sampling = operator.index(sampling)
    except TypeError:
        raise ValueError("Sampling factor must be an integer") from None
    if use_fwhm and metric != "gaussian":
        raise ValueError("FWHM is only valid for the gaussian metric")
    if nicest and metric in ("average", "median"):
        raise ValueError(f"NICEST is not implemented for the {metric} metric")
    if clip not in ("legacy", "robust", None):
        raise ValueError("clip must be 'legacy', 'robust', or None")
    if clip_side not in ("both", "low", "high", None):
        raise ValueError("clip_side must be 'both', 'low', 'high', or None")
    if metric == "median" and (clip == "robust" or clip_side is not None):
        raise ValueError("The median metric does not clip")
    if clip_side is None:
        clip_side = "low" if nicest and clip == "robust" else "both"
    clipping = {"clip": clip, "clip_sigma": clip_sigma, "clip_side": clip_side}
    if catalog.coordinates is None:
        raise ValueError("Map building requires source coordinates")

    # Pixel size uses the bandwidth as given; the kernel uses sigma
    pixsize = bandwidth / sampling
    if use_fwhm:
        bandwidth /= _STD2FWHM

    r_mask = _search_radius(metric, bandwidth)

    if header is None:
        kwargs.setdefault("proj_code", "TAN")
        map_header, grid_lon, grid_lat = data2grid(
            catalog.coordinates, pixsize=pixsize, **kwargs
        )
    elif kwargs:
        raise ValueError(f"WCS options {sorted(kwargs)} conflict with a target header")
    else:
        map_header, grid_lon, grid_lat = header2grid(
            header, catalog.coordinates.frame.replicate_without_data()
        )
    map_shape = grid_lon.shape
    n_pixels = grid_lon.size

    prime_header = fits.Header()
    prime_header["BWIDTH"] = (bandwidth, "Bandwidth of kernel (degrees)")
    prime_header["METRIC"] = (metric, "Metric used to create this map")
    if header is None:
        prime_header["SAMPLING"] = (sampling, "Sampling factor of map")
    prime_header["NICEST"] = (nicest, "Whether NICEST was activated")
    if nicest:
        prime_header["NICALPHA"] = (alpha, "NICEST number-count slope")
        prime_header["NICK"] = (nicest_k, "NICEST extinction coefficient")

    clipped = clip is not None and metric != "median"
    prime_header["CLIP"] = (clip if clipped else "none", "Outlier clipping method")
    if clipped:
        prime_header["CLIPSIG"] = (clip_sigma, "Clipping threshold (sigma)")
        prime_header["CLIPSIDE"] = (clip_side, "Clipped side(s) of the distribution")

    # Pixel-source pairs within the mask radius (exact radius query),
    # processed in pixel blocks to bound the pair-array memory. Sources
    # with non-finite coordinates or without a usable estimate are excluded
    # from the search.
    src_lon = catalog.coordinates.spherical.lon.degree
    src_lat = catalog.coordinates.spherical.lat.degree
    has_estimate = np.isfinite(catalog.extinction)
    if metric in _KERNEL_METRICS:
        has_estimate &= _usable(catalog.extinction, catalog.variance)
    src_ok = np.flatnonzero(np.isfinite(src_lon) & np.isfinite(src_lat) & has_estimate)
    tree = cKDTree(unit_vectors(src_lon[src_ok], src_lat[src_ok]))
    flat_lon, flat_lat = grid_lon.ravel(), grid_lat.ravel()
    grid_xyz = unit_vectors(flat_lon, flat_lat)
    chord = 2.0 * np.sin(np.radians(r_mask) / 2.0)

    map_ext = np.full(n_pixels, np.nan)
    map_var = np.full(n_pixels, np.nan)
    map_num = np.zeros(n_pixels, dtype=np.int64)
    map_rho = np.full(n_pixels, np.nan)
    map_density = np.full(n_pixels, np.nan)
    map_neff = np.zeros(n_pixels)
    # Factor from summed weights to sources per square degree
    peak = _kernel_weights(np.zeros(1), metric=metric, bandwidth=bandwidth)[0]
    per_area = 1.0 / (peak * _kernel_area(metric, bandwidth))

    # Pixels outside the projection (corners of all-sky maps) have no position
    on_sky = np.flatnonzero(np.isfinite(grid_xyz).all(axis=1))
    for block in _pixel_blocks(tree, grid_xyz, chord, on_sky):
        n_block = block.size
        neighbors = tree.query_ball_point(grid_xyz[block], r=chord, workers=-1)
        lengths = np.fromiter(
            (len(n) for n in neighbors), dtype=np.int64, count=n_block
        )
        pixel_idx = np.repeat(np.arange(n_block), lengths)
        source_idx = (
            src_ok[np.concatenate(neighbors).astype(np.int64)]
            if lengths.sum()
            else np.empty(0, dtype=np.int64)
        )

        distances = distance_sky(
            flat_lon[block][pixel_idx],
            flat_lat[block][pixel_idx],
            src_lon[source_idx],
            src_lat[source_idx],
        )
        w_spatial = _kernel_weights(distances, metric=metric, bandwidth=bandwidth)
        ext = catalog.extinction[source_idx]
        var = catalog.variance[source_idx]

        if metric == "average":
            results = _aggregate_average(ext, var, pixel_idx, n_block, **clipping)
        elif metric == "median":
            results = _aggregate_median(ext, var, pixel_idx, n_block)
        else:
            results = _aggregate_kernel(
                ext,
                var,
                w_spatial,
                pixel_idx,
                n_block,
                nicest=nicest,
                alpha=alpha,
                k_lambda=nicest_k,
                **clipping,
            )
        map_ext[block], map_var[block], map_num[block], map_rho[block] = results[:4]
        map_neff[block] = results[4]
        # Observed density: every source with an estimate, before clipping
        map_density[block] = per_area * _pixel_sums(w_spatial, pixel_idx, n_block)

    return ExtinctionMap(
        map_ext=map_ext.reshape(map_shape),
        map_var=map_var.reshape(map_shape),
        map_num=map_num.reshape(map_shape).astype(np.uint32),
        map_rho=map_rho.reshape(map_shape),
        map_header=map_header,
        prime_header=prime_header,
        map_density=map_density.reshape(map_shape),
        map_neff=map_neff.reshape(map_shape),
    )


def _usable(ext, var):
    """Sources with an estimate that inverse-variance weighting can use."""
    with np.errstate(invalid="ignore"):
        return np.isfinite(ext) & np.isfinite(var) & (var > 0)


def _aggregate_average(
    ext, var, pixel_idx, n_pixels, *, clip="legacy", clip_sigma=3.0, clip_side="both"
):
    """Plain average with outlier clipping (legacy 'average' metric).

    The variance is that of the mean, sum(var) / n^2 over the averaged
    sources. It is NaN if the variance of any of them is not finite or
    negative, since nothing is known about their errors.
    """
    clipped = _clip(
        ext,
        var,
        np.where(np.isfinite(ext), 1.0, np.nan),
        pixel_idx,
        n_pixels,
        clip=clip,
        clip_sigma=clip_sigma,
        clip_side=clip_side,
    )
    ext = np.where(clipped, np.nan, ext)

    finite = np.isfinite(ext)
    num = _pixel_counts(finite, pixel_idx, n_pixels)
    with np.errstate(divide="ignore", invalid="ignore"):
        map_ext = _pixel_sums(ext, pixel_idx, n_pixels) / num
        # Only averaged sources contribute their variance
        unknown = finite & ~(np.isfinite(var) & (var >= 0))
        map_var = _pixel_sums(np.where(finite, var, np.nan), pixel_idx, n_pixels)
        map_var /= num.astype(np.float64) ** 2
    map_ext[num == 0] = np.nan
    map_var[(num == 0) | (_pixel_counts(unknown, pixel_idx, n_pixels) > 0)] = np.nan
    map_rho = np.full(n_pixels, np.nan)
    return map_ext, map_var, num, map_rho, num


def _aggregate_median(ext, var, pixel_idx, n_pixels):
    """Median per pixel and its variance (legacy 'median' metric).

    The variance is the large-sample value for a Gaussian parent,
    (pi / 2) (1.4826 MAD)^2 / n, with MAD the median absolute deviation. It is
    undefined for a single source.
    """
    map_ext = np.full(n_pixels, np.nan)
    map_var = np.full(n_pixels, np.nan)
    num = np.zeros(n_pixels, dtype=np.int64)

    finite = np.isfinite(ext)
    pix, values = pixel_idx[finite], ext[finite]
    order = np.argsort(pix, kind="stable")
    pix, values = pix[order], values[order]
    bounds = np.searchsorted(pix, np.arange(n_pixels + 1))
    for p in range(n_pixels):
        chunk = values[bounds[p] : bounds[p + 1]]
        if chunk.size:
            med = np.median(chunk)
            map_ext[p] = med
            num[p] = chunk.size
            if chunk.size > 1:
                std = _MAD2STD * np.median(np.abs(chunk - med))
                map_var[p] = 0.5 * np.pi * std**2 / chunk.size
    map_rho = np.full(n_pixels, np.nan)
    return map_ext, map_var, num, map_rho, num


def _aggregate_kernel(
    ext,
    var,
    w_spatial,
    pixel_idx,
    n_pixels,
    *,
    nicest,
    alpha,
    k_lambda,
    clip="legacy",
    clip_sigma=3.0,
    clip_side="both",
):
    """Inverse-variance kernel smoothing with optional NICEST correction."""
    # Only sources with a usable estimate enter any plane, including the
    # density: a NaN extinction with finite variance must neither dilute the
    # weight sum nor count toward rho (with or without NICEST). Sources
    # outside the kernel support (zero weight) neither count nor enter the
    # scatter used for clipping
    usable = _usable(ext, var) & (w_spatial > 0)
    ext = np.where(usable, ext, np.nan)
    var = np.where(usable, var, np.nan)
    w_spatial = np.where(usable, w_spatial, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        w_total = w_spatial / var

    # Outlier clipping, before any NICEST weight
    clipped = _clip(
        ext,
        var,
        w_total if clip == "legacy" else w_spatial,
        pixel_idx,
        n_pixels,
        clip=clip,
        clip_sigma=clip_sigma,
        clip_side=clip_side,
    )
    ext = np.where(clipped, np.nan, ext)
    var = np.where(clipped, np.nan, var)
    w_spatial = np.where(clipped, np.nan, w_spatial)
    w_total = np.where(clipped, np.nan, w_total)

    if nicest:
        beta = np.log(10.0) * alpha * k_lambda
        boost = 10.0 ** (alpha * k_lambda * ext)
        w_spatial = w_spatial * boost
        w_total = w_total * boost

        sum_w = _pixel_sums(w_total, pixel_idx, n_pixels)
        with np.errstate(divide="ignore", invalid="ignore"):
            # Bias correction, Lombardi (2009) Eq. 34
            vbar = _pixel_sums(w_total * var, pixel_idx, n_pixels) / sum_w
            map_cor = beta * vbar
            # First-order error propagation of the full estimator
            # A = sum(p A_n) - beta sum(p var_n), p_n = W_n / sum(W), for fixed
            # variances and clipped set: dA/dA_n = p_n [1 + beta (A_n - A0)
            # - beta^2 (var_n - vbar)] with A0 = sum(p A_n). Reduces to the
            # NICER variance for alpha -> 0 (the legacy form did not).
            a0 = _pixel_sums(w_total * ext, pixel_idx, n_pixels) / sum_w
            deriv = w_total * (
                1.0 + beta * (ext - a0[pixel_idx]) - beta**2 * (var - vbar[pixel_idx])
            )
            map_var = _pixel_sums(deriv**2 * var, pixel_idx, n_pixels) / sum_w**2
    else:
        sum_w = _pixel_sums(w_total, pixel_idx, n_pixels)
        with np.errstate(divide="ignore", invalid="ignore"):
            map_var = _pixel_sums(w_total**2 * var, pixel_idx, n_pixels) / sum_w**2
        map_cor = np.zeros(n_pixels)

    valid_pair = np.isfinite(w_total * ext)
    num = _pixel_counts(valid_pair, pixel_idx, n_pixels)
    with np.errstate(divide="ignore", invalid="ignore"):
        map_ext = _pixel_sums(w_total * ext, pixel_idx, n_pixels) / sum_w - map_cor
    map_rho = _pixel_sums(w_spatial, pixel_idx, n_pixels)

    with np.errstate(divide="ignore", invalid="ignore"):
        neff = sum_w**2 / _pixel_sums(w_total**2, pixel_idx, n_pixels)

    map_ext[num == 0] = np.nan
    map_rho[num == 0] = np.nan
    neff[num == 0] = 0.0
    return map_ext, map_var, num, map_rho, neff


class ExtinctionMap:
    """Gridded extinction map with variance, source count, and density planes.

    Parameters
    ----------
    map_ext, map_var : ndarray
        2-d extinction and variance maps.
    map_num : ndarray
        Number of sources with positive weight per pixel.
    map_rho : ndarray
        Sum of the spatial weights per pixel (legacy density). Normalized by
        the 1-d kernel integral and, for NICEST, multiplied by the extinction
        weight; use `map_density` for the source density on the sky.
    map_header : fits.Header
        WCS header of the pixel grid.
    prime_header : fits.Header, optional
        Metadata header (bandwidth, metric, sampling, NICEST flag).
    map_density : ndarray, optional
        Observed surface density in sources per square degree: all sources
        with an extinction estimate, smoothed with the kernel normalized over
        its area, before clipping and without the NICEST weight. Not
        corrected for survey edges.
    map_neff : ndarray, optional
        Effective number of sources, (sum W)^2 / sum W^2 for the final
        weights W (kernel, inverse variance, NICEST).
    """

    def __init__(
        self,
        map_ext: np.ndarray,
        map_var: np.ndarray,
        map_num: np.ndarray,
        map_rho: np.ndarray,
        map_header: fits.Header,
        prime_header: fits.Header | None = None,
        map_density: np.ndarray | None = None,
        map_neff: np.ndarray | None = None,
    ) -> None:
        if map_ext.ndim != 2 or map_var.ndim != 2:
            raise ValueError("Extinction and variance maps must be 2D")
        self.map_ext = map_ext
        self.map_var = map_var
        self.map_num = map_num
        self.map_rho = map_rho
        self.map_density = map_density
        self.map_neff = map_neff
        self.map_header = map_header
        self.prime_header = fits.Header() if prime_header is None else prime_header

    @property
    def shape(self) -> tuple[int, int]:
        return self.map_ext.shape

    @property
    def map_err(self) -> np.ndarray:
        """1-sigma error map."""
        return np.sqrt(self.map_var)

    def save(self, path: str, overwrite: bool = True) -> None:
        """Write the map to FITS.

        Primary HDU, then the ext/var/num/rho images, then DENSITY and NEFF
        (named extensions) if available.
        """
        hdulist = fits.HDUList(
            [
                fits.PrimaryHDU(header=self.prime_header),
                fits.ImageHDU(data=self.map_ext, header=self.map_header),
                fits.ImageHDU(data=self.map_var, header=self.map_header),
                fits.ImageHDU(
                    data=self.map_num.astype(np.int64), header=self.map_header
                ),
                fits.ImageHDU(data=self.map_rho, header=self.map_header),
            ]
        )
        for name, data in (("DENSITY", self.map_density), ("NEFF", self.map_neff)):
            if data is not None:
                hdulist.append(
                    fits.ImageHDU(data=data, header=self.map_header, name=name)
                )
        hdulist.writeto(path, overwrite=overwrite)

    @classmethod
    def from_fits(cls, path: str) -> ExtinctionMap:
        """Read a map written by `save`."""
        with fits.open(path) as hdulist:
            # Absent in files written before these planes existed
            density, neff = (
                hdulist[name].data.astype(np.float64) if name in hdulist else None
                for name in ("DENSITY", "NEFF")
            )
            return cls(
                map_ext=hdulist[1].data.astype(np.float64),
                map_var=hdulist[2].data.astype(np.float64),
                map_num=hdulist[3].data.astype(np.uint32),
                map_rho=hdulist[4].data.astype(np.float64),
                map_header=hdulist[1].header,
                prime_header=hdulist[0].header,
                map_density=density,
                map_neff=neff,
            )

    def plot(self, path: str | None = None, figsize: float = 10.0):
        """Plot the extinction and error maps (requires matplotlib)."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as err:
            raise ImportError(
                "Plotting requires matplotlib; install with 'pip install pnicer[plot]'"
            ) from err
        from astropy.wcs import WCS

        wcs_proj = WCS(self.map_header)
        aspect = self.shape[0] / self.shape[1]
        fig, axes = plt.subplots(
            2,
            1,
            figsize=(figsize, 2 * figsize * aspect + 1),
            subplot_kw={"projection": wcs_proj},
            constrained_layout=True,
        )
        for ax, data, label in (
            (axes[0], self.map_ext, "Extinction"),
            (axes[1], self.map_err, "Error"),
        ):
            finite = np.isfinite(data)
            vmin, vmax = (
                np.percentile(data[finite], [1, 99]) if finite.any() else (0, 1)
            )
            im = ax.imshow(
                data,
                origin="lower",
                interpolation="nearest",
                vmin=vmin,
                vmax=vmax,
                cmap="binary",
            )
            fig.colorbar(im, ax=ax, label=label, shrink=0.8)
        if path is None:
            plt.show()
        else:
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(shape={self.shape})"
