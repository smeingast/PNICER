"""Per-source point-estimate extinction catalogs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from astropy.coordinates import SkyCoord

from pnicer.photometry import _fill_masked

if TYPE_CHECKING:
    from astropy.io import fits
    from astropy.units import Quantity
    from astropy.wcs import WCS

    from pnicer.mapping import ExtinctionMap

__all__ = ["ExtinctionCatalog"]


class ExtinctionCatalog:
    """Extinction point estimates with variances for a source catalog.

    Produced by `Photometry.nicer` or `ExtinctionPosterior.discretize`.

    Parameters
    ----------
    extinction : ndarray, shape (N,)
        Extinction per source (in units of A_ref); NaN where no estimate.
        Masked entries, here and in `variance`, become NaN.
    variance : ndarray, shape (N,)
        Variance of the estimate.
    coordinates : SkyCoord, optional
        Source coordinates; required for map building.
    extinction_vector : ndarray, optional
        Extinction-law coefficients per band of the parent data (used by the
        NICEST map correction).
    """

    def __init__(
        self,
        extinction: np.ndarray,
        variance: np.ndarray,
        coordinates: SkyCoord | None = None,
        extinction_vector: np.ndarray | None = None,
    ) -> None:
        self.extinction = np.asarray(_fill_masked(extinction), dtype=np.float64)
        self.variance = np.asarray(_fill_masked(variance), dtype=np.float64)
        if self.extinction.shape != self.variance.shape:
            raise ValueError("Extinction and variance shapes differ")
        if coordinates is not None and len(coordinates) != self.extinction.size:
            raise ValueError("Coordinates must have one entry per source")
        self.coordinates = coordinates
        self.extinction_vector = (
            None
            if extinction_vector is None
            else np.asarray(extinction_vector, dtype=np.float64)
        )

    @property
    def n_sources(self) -> int:
        return self.extinction.size

    @property
    def error(self) -> np.ndarray:
        """1-sigma error per source."""
        return np.sqrt(self.variance)

    def build_map(
        self,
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
        clip_side: str = "both",
        header: fits.Header | WCS | None = None,
        **kwargs,
    ) -> ExtinctionMap:
        """Build a smoothed extinction map from the catalog.

        Parameters
        ----------
        bandwidth : float or Quantity
            Kernel bandwidth; floats are interpreted as degrees. Standard
            deviation of the Gaussian (truncated at 3 bandwidths), radius of
            the Epanechnikov and triangular kernels. "uniform" averages
            within a radius of 3 bandwidths, "average" and "median" within
            half a bandwidth (legacy conventions).
        metric : str
            Smoothing metric: "gaussian", "epanechnikov", "triangular",
            "uniform", "average", or "median".
        sampling : int
            Pixels per bandwidth (map pixel size = bandwidth / sampling).
        use_fwhm : bool
            Interpret `bandwidth` as the FWHM of the Gaussian kernel
            (gaussian metric only).
        nicest : bool
            Apply the NICEST correction (Lombardi 2009) for unresolved
            substructure and foreground bias (kernel metrics only).
        alpha : float
            NICEST number-count slope (1/3 for the NIR K band).
        nicest_k : float
            Extinction coefficient of the band the slope refers to, in the
            same units as the extinction estimates (1.0 when estimates are
            in units of the reference band, following Lombardi 2009). The
            legacy implementation used the maximum of the feature reddening
            vector instead, which made the correction depend on the input
            type (0.95 for the 2017 color-based setup).
        clip : str, optional
            Outlier rejection per pixel, before the NICEST weighting.
            "legacy": distance from the inverse-variance weighted mean above
            `clip_sigma` times the unweighted standard deviation. A single
            precise foreground star can then reject all background stars,
            and the rare stars seen through dense substructure are lost.
            None: no clipping. The median metric never clips.
        clip_sigma : float
            Clipping threshold, finite and positive. Not used, and not
            checked, without clipping; the same applies to `clip_side`.
        clip_side : str
            Reject outliers on "both" sides, or only at "low" or "high"
            extinction. The NICEST correction relies on the rare
            high-extinction sources, which "low" keeps; high outliers such as
            young stars must then be removed from the catalog beforehand.
        header : fits.Header or WCS, optional
            Existing image grid (e.g. of a dust emission map) on whose pixel
            centers the map is evaluated, in any celestial frame. `sampling`
            is then unused. By default the grid is derived from the catalog.
        **kwargs
            Additional WCS options (e.g. ``proj_code="TAN"``) of the default
            grid, which is limited to 2^31 pixels.

        For the kernel metrics, sources with non-finite extinction or
        variance, or with variance <= 0, are ignored in all map planes; the
        "average" and "median" metrics use every source with a finite
        extinction. The variance of an "average" pixel is NaN if any of the
        averaged sources has a non-finite or negative variance. The variance
        of a "median" pixel is the large-sample value for independent sources
        with Gaussian scatter, estimated from their median absolute deviation.
        Averaged over many pixels, it is about 1.7 times too large for two
        sources and accurate to about 10 percent from five; the value of a
        single pixel with few sources is very uncertain. It is NaN for one
        source.

        Returns
        -------
        ExtinctionMap
        """
        from pnicer.mapping import build_map

        return build_map(
            self,
            bandwidth=bandwidth,
            metric=metric,
            sampling=sampling,
            use_fwhm=use_fwhm,
            nicest=nicest,
            alpha=alpha,
            nicest_k=nicest_k,
            clip=clip,
            clip_sigma=clip_sigma,
            clip_side=clip_side,
            header=header,
            **kwargs,
        )

    def to_table(self):
        """Return the catalog as an astropy Table."""
        from astropy.table import Table

        columns = {
            "extinction": self.extinction,
            "variance": self.variance,
            "error": self.error,
        }
        if self.coordinates is not None:
            columns["lon"] = self.coordinates.spherical.lon.degree
            columns["lat"] = self.coordinates.spherical.lat.degree
        return Table(columns)

    def __repr__(self) -> str:
        n_good = int(np.isfinite(self.extinction).sum())
        return (
            f"{type(self).__name__}(n_sources={self.n_sources}, n_estimates={n_good})"
        )
