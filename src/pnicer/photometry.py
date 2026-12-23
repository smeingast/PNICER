"""Input data containers: band photometry and direct color measurements.

The estimators in this package operate in color space. Both containers expose
the same protocol: per-source observed color vectors grouped by missingness
pattern, each group carrying a projection matrix from the full color space and
per-source error covariance matrices (Lombardi 2018, Sect. 2.1 and 2.4).
Missing measurements are encoded as NaN throughout.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.units import Quantity, Unit, UnrecognizedUnit

if TYPE_CHECKING:
    from pnicer.catalog import ExtinctionCatalog
    from pnicer.model import IntrinsicColorModel
    from pnicer.posterior import ExtinctionPosterior

__all__ = ["Colors", "PatternGroup", "Photometry"]


# Larger errors (mag) are placeholders. In the color covariance, the variance of
# the band cancels only to its own roundoff, about 1e-16 * error^2, which must
# stay well below the variances of the other bands.
_MAX_ERROR = 1e3

# The detection patterns are encoded as bits of signed 64-bit integers
_MAX_FEATURES = 62


def _valid_errors(errors: np.ndarray) -> np.ndarray:
    """Mask of usable 1-sigma errors: positive and at most `_MAX_ERROR`."""
    with np.errstate(invalid="ignore"):
        return (errors > 0) & (errors <= _MAX_ERROR)


@dataclass(frozen=True)
class PatternGroup:
    """Sources sharing one missingness pattern, in observed color space.

    Attributes
    ----------
    key : tuple of int
        Indices of the observed features (bands for `Photometry`, colors for
        `Colors`) defining this pattern.
    indices : ndarray of int, shape (n,)
        Indices of the group's sources in the parent catalog.
    projection : ndarray, shape (d, D)
        Projection matrix P from the full D-dimensional color space to the
        d observed color combinations.
    colors : ndarray, shape (n, d)
        Observed color vectors.
    covariances : ndarray, shape (n, d, d)
        Per-source measurement error covariance matrices of `colors`.
    """

    key: tuple[int, ...]
    indices: np.ndarray
    projection: np.ndarray
    colors: np.ndarray
    covariances: np.ndarray

    @property
    def n_sources(self) -> int:
        return self.indices.size


def _fill_masked(values):
    """Float array with NaN at masked entries; unmasked input passes through.

    `np.asarray` silently drops the mask of masked arrays and masked table
    columns and exposes the fill values underneath (e.g. 99.99).
    """
    mask = getattr(values, "mask", None)
    # pandas objects have an unrelated `mask` method
    if mask is None or callable(mask):
        return values
    data = np.array(getattr(values, "unmasked", values), dtype=np.float64)
    data[np.broadcast_to(np.asarray(mask), data.shape)] = np.nan
    return data


def _fill_masked_angles(values):
    """Like `_fill_masked`, but keeps the unit of a coordinate column.

    Sexagesimal strings are left to the parser of `SkyCoord`, which accepts
    NaN among them.
    """
    mask = getattr(values, "mask", False)
    if not np.any(mask):
        return getattr(values, "unmasked", values)
    data = np.array(getattr(values, "unmasked", values))
    if data.dtype.kind in "SUO":
        strings = data.astype(str) if data.dtype.kind == "S" else data
        return np.where(mask, np.nan, strings.astype(object))
    filled = _fill_masked(values)
    unit = getattr(values, "unit", None)
    return filled if filled is values or unit is None else Quantity(filled, unit)


def _fits_columns(path: str, extension, names) -> dict:
    """Columns `names` of a FITS table, with their null values and units.

    `astropy.table.Table.read` does the same for simple tables. It misses the
    null values of scaled integers, fails for those of ASCII tables, and reads
    all columns. Units unknown to astropy are dropped.
    """
    from astropy.io import fits
    from astropy.table import MaskedColumn

    columns = {}
    with fits.open(path) as hdul:
        data = hdul[extension].data
        records = data.view(np.ndarray)
        for name in names:
            definition = data.columns[name]  # ignores the case if necessary
            values = np.asarray(data[name])
            stored = records[definition.name]
            null = definition.null
            mask = np.zeros(values.shape, dtype=bool)
            if values.dtype.kind == "U":
                mask = np.strings.strip(values) == ""
            elif null is not None and stored.dtype.kind == "S":  # ASCII table
                mask = np.strings.strip(stored) == str(null).strip().encode()
            elif null is not None:
                # Defined for the stored integers, but astropy writes the scaled
                # value for unsigned ones
                mask = (stored == null) | (values == null)
            unit = None
            if definition.unit:
                unit = Unit(definition.unit, format="fits", parse_strict="silent")
                if isinstance(unit, UnrecognizedUnit):
                    unit = None
            columns[name] = MaskedColumn(values, mask=mask, unit=unit)
    return columns


def _as_2d_float(
    values: Mapping[str, np.ndarray], names: tuple[str, ...]
) -> np.ndarray:
    """Stack a name-keyed mapping of 1-d arrays into an (n_names, N) float array.

    Masked entries become NaN (missing).
    """
    arrays = [
        np.asarray(_fill_masked(values[name]), dtype=np.float64).ravel()
        for name in names
    ]
    lengths = {a.size for a in arrays}
    if len(lengths) != 1:
        raise ValueError(f"All input arrays must have equal length, got {lengths}")
    return np.vstack(arrays)


class _ColorSpaceBase:
    """Shared machinery for color-space inputs (see subclasses)."""

    # Subclasses set these in __init__:
    _colors: np.ndarray  # (N, D) with NaN for missing
    _reddening: np.ndarray  # (D,)
    _color_names: tuple[str, ...]
    coordinates: SkyCoord | None

    @property
    def n_sources(self) -> int:
        """Number of sources in the catalog."""
        return self._colors.shape[0]

    @property
    def n_colors(self) -> int:
        """Dimensionality D of the full color space."""
        return self._colors.shape[1]

    @property
    def color_names(self) -> tuple[str, ...]:
        """Names of the full color-space axes."""
        return self._color_names

    @property
    def colors(self) -> np.ndarray:
        """Full color vectors, shape (N, D); NaN where not measurable."""
        return self._colors.copy()

    @property
    def raw_colors(self) -> np.ndarray:
        """Color vectors masked by value validity only, shape (N, D).

        Unlike `colors`, entries with missing *errors* are kept. The
        estimators do not use them.

        .. deprecated:: 2.3
            Will be removed in version 3.0.
        """
        warnings.warn(
            "`raw_colors` is deprecated and will be removed in version 3.0; "
            "the estimators use `colors`",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._raw_color_values()

    def _raw_color_values(self) -> np.ndarray:
        """Colors masked by value validity only. Subclasses override this
        where value and error validity differ."""
        return self.colors

    @property
    def reddening_vector(self) -> np.ndarray:
        """Reddening vector k in color space, shape (D,)."""
        return self._reddening.copy()

    def pattern_groups(self, min_dim: int = 1) -> list[PatternGroup]:
        """Group sources by missingness pattern.

        Parameters
        ----------
        min_dim : int
            Minimum dimensionality of the observed color space for a source
            to be included. Sources below this yield no estimate.

        Returns
        -------
        list of PatternGroup
        """
        raise NotImplementedError

    def _require_coordinates(self) -> SkyCoord:
        if self.coordinates is None:
            raise ValueError(
                "This operation requires source coordinates, but none were given"
            )
        return self.coordinates

    # ------------------------------------------------------------------ #
    # Estimator entry points (implemented in their own modules)
    # ------------------------------------------------------------------ #

    def nicer(
        self,
        control: _ColorSpaceBase | None = None,
        *,
        color0: np.ndarray | None = None,
        color0_cov: np.ndarray | None = None,
        min_dim: int = 1,
        control_method: str = "sample",
    ) -> ExtinctionCatalog:
        """NICER extinction estimates (Lombardi & Alves 2001).

        Parameters
        ----------
        control : Photometry or Colors, optional
            Extinction-free control field. Alternatively give `color0`.
        color0 : ndarray, optional
            Intrinsic colors, shape (D,), used when no control field is given.
        color0_cov : ndarray, optional
            Covariance of the intrinsic colors, shape (D, D) or (D,) for a
            diagonal. Zero if omitted. NaN marks unknown values, here and in
            `color0`; sources that need them get no estimate.
        min_dim : int
            Minimum number of observed colors required per source.
        control_method : str
            How the control field defines the intrinsic colors. "sample":
            mean and covariance of the observed colors; the covariance then
            contains the measurement errors of the control field.
            "deconvolved": single Gaussian with the errors of each source
            removed.

        Sources that use a color not measured in the control field get no
        estimate (NaN), even if their other colors are measured there. For
        "deconvolved", some control source must be observed in all bands of
        a science source.

        Returns
        -------
        ExtinctionCatalog
        """
        from pnicer.nicer import nicer

        return nicer(
            self,
            control=control,
            color0=color0,
            color0_cov=color0_cov,
            min_dim=min_dim,
            control_method=control_method,
        )

    def fit_intrinsic_colors(
        self,
        n_components: int | str = 5,
        *,
        max_components: int = 8,
        random_state: int | None = None,
        **kwargs,
    ) -> IntrinsicColorModel:
        """Fit the intrinsic color distribution of this (control) field.

        Uses extreme deconvolution (Bovy et al. 2011): a Gaussian mixture in
        the full color space, deconvolved from the per-source measurement
        errors. See `pnicer.model.IntrinsicColorModel.fit`.
        """
        from pnicer.model import IntrinsicColorModel

        return IntrinsicColorModel.fit(
            self,
            n_components=n_components,
            max_components=max_components,
            random_state=random_state,
            **kwargs,
        )

    def pnicer(
        self,
        control: _ColorSpaceBase | IntrinsicColorModel,
        *,
        adaptive: bool = False,
        **kwargs,
    ) -> ExtinctionPosterior:
        """PNICER extinction posteriors (Meingast+ 2017; Lombardi 2018).

        Parameters
        ----------
        control : Photometry, Colors, or IntrinsicColorModel
            Control field, or an already fitted intrinsic color model.
        adaptive : bool
            Apply the adaptive control-field iterations correcting for the
            extinction-dependent population change (Lombardi 2018,
            Sect. 2.6). Requires band-based (magnitude) control data.
        **kwargs
            Passed to `IntrinsicColorModel.posterior` (and, when `control`
            is not yet a model, to `fit_intrinsic_colors`).

        Returns
        -------
        ExtinctionPosterior
        """
        from pnicer.model import IntrinsicColorModel

        if not isinstance(control, IntrinsicColorModel):
            fit_keys = (
                "n_components",
                "max_components",
                "random_state",
                "reg_covar",
                "tol",
                "max_iter",
                "min_sources",
                "completeness",
                "n_init",
            )
            fit_kwargs = {k: kwargs.pop(k) for k in fit_keys if k in kwargs}
            control = control.fit_intrinsic_colors(**fit_kwargs)
        return control.posterior(self, adaptive=adaptive, **kwargs)


def stack_projections(groups: list[PatternGroup]) -> np.ndarray:
    """Projections of pattern groups, zero-padded to one (n, D, D) array."""
    n_dim = groups[0].projection.shape[1]
    stack = np.zeros((len(groups), n_dim, n_dim))
    for padded, group in zip(stack, groups, strict=True):
        padded[: group.projection.shape[0]] = group.projection
    return stack


def row_spaces(projections: np.ndarray) -> np.ndarray:
    """Orthogonal projectors onto the row spaces of (n, D, D) projections."""
    return np.linalg.pinv(projections) @ projections


def covered_groups(
    science: _ColorSpaceBase,
    control_projections: np.ndarray | None,
    min_dim: int = 1,
    stacklevel: int = 3,
) -> list[PatternGroup]:
    """Pattern groups of `science` that the control field constrains.

    A deconvolved fit describes a combination of colors only if some control
    sources show all of them together: the means along unobserved directions
    keep their starting values, and correlations between colors measured for
    different sources are not determined. A science pattern is therefore used
    if its projection lies in the row space of a single control projection.
    For magnitudes: if some control source is observed in all its bands.

    Parameters
    ----------
    science : Photometry or Colors
    control_projections : ndarray, shape (n, D, D), optional
        See `stack_projections`; without them, nothing is checked.
    min_dim : int
        See `pattern_groups`.
    stacklevel : int
        Of the warning about the sources left out.
    """
    groups = science.pattern_groups(min_dim=min_dim)
    if control_projections is None:
        return groups
    spaces = row_spaces(control_projections)
    names = getattr(science, "band_names", science.color_names)
    covered, missing = [], []
    for group in groups:
        proj = group.projection
        if np.isclose(proj @ spaces, proj).all(axis=(1, 2)).any():
            covered.append(group)
        else:
            pattern = ", ".join(names[i] for i in group.key)
            missing.append(f"({pattern}): {group.n_sources}")
    if missing:
        warnings.warn(
            "No estimate for science sources observed in combinations that no "
            f"control-field source covers; numbers of sources: {'; '.join(missing)}",
            RuntimeWarning,
            stacklevel=stacklevel,
        )
    return covered


def check_band_order(
    science: _ColorSpaceBase, band_names: tuple[str, ...] | None, reference: str
) -> None:
    """Reject science data with the bands of `reference` in another order.

    The colors are formed from consecutive bands, so that another order gives
    other colors; their names alone do not show that they are related. Bands
    are matched by position, and some may have another name in `reference`,
    but those with the same name must have the same position. Inputs without
    band names are not checked.
    """
    names = getattr(science, "band_names", None)
    if names is None or band_names is None:
        return
    shared = set(names) & set(band_names)
    if any(names.index(name) != band_names.index(name) for name in shared):
        raise ValueError(
            f"Science band order {names} does not match the {reference}'s {band_names}"
        )


class Photometry(_ColorSpaceBase):
    """Band photometry with errors, an extinction law, and coordinates.

    Colors are formed from consecutive bands (c_i = m_i - m_{i+1}); band
    order therefore defines the color basis. For sources with missing bands,
    colors chain across the gaps, encoded by per-pattern projection matrices.

    Parameters
    ----------
    magnitudes : mapping of str to array
        Band magnitudes, one 1-d array per band. Iteration order of the
        mapping defines the band order; NaN marks missing measurements.
    errors : mapping of str to array
        1-sigma magnitude errors, same keys and lengths. NaN, non-positive
        errors, and errors above 1000 mag mark the measurement as missing.
    extinction : mapping of str to float
        Extinction-law coefficients A_band / A_ref for each band (e.g.
        ``{"J": 2.5, "H": 1.55, "Ks": 1.0}`` normalized to Ks).
    coordinates : SkyCoord, optional
        Source coordinates; required for map building.
    """

    def __init__(
        self,
        magnitudes: Mapping[str, np.ndarray],
        errors: Mapping[str, np.ndarray],
        extinction: Mapping[str, float],
        coordinates: SkyCoord | None = None,
    ) -> None:
        names = tuple(magnitudes.keys())
        if len(names) < 2:
            raise ValueError("At least two bands are required")
        if len(names) > _MAX_FEATURES:
            raise ValueError(f"At most {_MAX_FEATURES} bands are supported")
        for source, label in ((errors, "errors"), (extinction, "extinction")):
            missing = set(names) - set(source.keys())
            if missing:
                raise ValueError(f"Bands {sorted(missing)} missing from {label}")

        self.band_names = names
        self._mags = _as_2d_float(magnitudes, names).T  # (N, n_bands)
        self._errs = _as_2d_float(errors, names).T
        if self._errs.shape != self._mags.shape:
            raise ValueError("Magnitude and error arrays must have equal length")
        self._extinction = np.array(
            [float(extinction[n]) for n in names], dtype=np.float64
        )

        if coordinates is not None and len(coordinates) != self._mags.shape[0]:
            raise ValueError("Coordinates must have one entry per source")
        self.coordinates = coordinates

        # Full color space: consecutive-band colors
        self._color_names = tuple(f"{a}-{b}" for a, b in itertools.pairwise(names))
        self._reddening = np.diff(self._extinction) * -1.0  # ext_i - ext_{i+1}
        with np.errstate(invalid="ignore"):
            self._raw_colors = self._mags[:, :-1] - self._mags[:, 1:]
        observed = self.observed_bands
        pair_ok = observed[:, :-1] & observed[:, 1:]
        colors = self._raw_colors.copy()
        colors[~pair_ok] = np.nan
        self._colors = colors

    def _raw_color_values(self) -> np.ndarray:
        """Colors masked by magnitude validity only (error columns ignored)."""
        return self._raw_colors.copy()

    @property
    def n_bands(self) -> int:
        """Number of photometric bands."""
        return len(self.band_names)

    @property
    def magnitudes(self) -> np.ndarray:
        """Band magnitudes, shape (N, n_bands); NaN = missing."""
        return self._mags.copy()

    @property
    def magnitude_errors(self) -> np.ndarray:
        """Band magnitude errors, shape (N, n_bands)."""
        return self._errs.copy()

    @property
    def extinction_vector(self) -> np.ndarray:
        """Extinction-law coefficients per band, shape (n_bands,)."""
        return self._extinction.copy()

    @property
    def observed_bands(self) -> np.ndarray:
        """Boolean mask of usable measurements, shape (N, n_bands)."""
        return np.isfinite(self._mags) & _valid_errors(self._errs)

    def pattern_groups(self, min_dim: int = 1) -> list[PatternGroup]:
        observed = self.observed_bands
        groups: list[PatternGroup] = []
        # Encode each row's pattern as an integer for fast uniquing
        code = observed @ (1 << np.arange(self.n_bands, dtype=np.int64))
        for pattern_code in np.unique(code):
            band_idx = np.flatnonzero((pattern_code >> np.arange(self.n_bands)) & 1)
            if band_idx.size - 1 < min_dim:
                continue
            src_idx = np.flatnonzero(code == pattern_code)

            # Projection: observed color j = m_{s_j} - m_{s_{j+1}} = sum of
            # full consecutive colors from s_j to s_{j+1}-1
            d = band_idx.size - 1
            proj = np.zeros((d, self.n_colors), dtype=np.float64)
            for j in range(d):
                proj[j, band_idx[j] : band_idx[j + 1]] = 1.0

            mags = self._mags[np.ix_(src_idx, band_idx)]
            errs = self._errs[np.ix_(src_idx, band_idx)]
            colors = mags[:, :-1] - mags[:, 1:]

            # Tridiagonal error covariance of consecutive colors (L18 Eq. 6)
            var = errs**2
            cov = np.zeros((src_idx.size, d, d), dtype=np.float64)
            diag = np.arange(d)
            cov[:, diag, diag] = var[:, :-1] + var[:, 1:]
            if d > 1:
                off = np.arange(d - 1)
                cov[:, off, off + 1] = -var[:, 1:-1]
                cov[:, off + 1, off] = -var[:, 1:-1]

            groups.append(
                PatternGroup(
                    key=tuple(int(b) for b in band_idx),
                    indices=src_idx,
                    projection=proj,
                    colors=colors,
                    covariances=cov,
                )
            )
        return groups

    @classmethod
    def from_table(
        cls,
        table,
        bands: Mapping[str, tuple[str, str]],
        extinction: Mapping[str, float],
        lon: str | None = None,
        lat: str | None = None,
        frame: str = "icrs",
        unit: str = "deg",
    ) -> Photometry:
        """Build a `Photometry` instance from a table-like object.

        Parameters
        ----------
        table
            Anything supporting column access by name (astropy Table,
            FITS record array, pandas DataFrame, dict of arrays). Masked
            entries are treated as missing (NaN).
        bands : mapping of str to (str, str)
            Band name -> (magnitude column, error column); order defines the
            color basis.
        extinction : mapping of str to float
            Extinction-law coefficients per band.
        lon, lat : str, optional
            Column names of the source coordinates.
        frame : str
            Coordinate frame, e.g. "icrs" or "galactic".
        unit : str
            Unit of coordinate columns that do not carry their own unit.
        """
        magnitudes = {
            name: np.asarray(_fill_masked(table[m])) for name, (m, _) in bands.items()
        }
        errors = {
            name: np.asarray(_fill_masked(table[e])) for name, (_, e) in bands.items()
        }
        coordinates = None
        if lon is not None and lat is not None:
            lon_col = _fill_masked_angles(table[lon])
            lat_col = _fill_masked_angles(table[lat])
            kw = (
                {"l": lon_col, "b": lat_col}
                if frame == "galactic"
                else {"ra": lon_col, "dec": lat_col}
            )
            coordinates = SkyCoord(frame=frame, unit=unit, **kw)
        return cls(
            magnitudes=magnitudes,
            errors=errors,
            extinction=extinction,
            coordinates=coordinates,
        )

    @classmethod
    def from_fits(
        cls,
        path: str,
        bands: Mapping[str, tuple[str, str]],
        extinction: Mapping[str, float],
        extension: int = 1,
        lon: str | None = None,
        lat: str | None = None,
        frame: str = "icrs",
        unit: str = "deg",
    ) -> Photometry:
        """Build a `Photometry` instance from a FITS table; see `from_table`.

        The null values of integer columns (TNULL) are missing measurements,
        and coordinates are converted from the unit in the file (TUNIT). The
        argument `unit` applies to columns without a unit, or with one that
        astropy does not recognize.
        """
        names = [column for pair in bands.values() for column in pair]
        if lon is not None and lat is not None:
            names += [lon, lat]
        return cls.from_table(
            _fits_columns(path, extension, names),
            bands=bands,
            extinction=extinction,
            lon=lon,
            lat=lat,
            frame=frame,
            unit=unit,
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(bands={list(self.band_names)}, "
            f"n_sources={self.n_sources})"
        )


class Colors(_ColorSpaceBase):
    """Direct color measurements with independent errors.

    Use this when only colors (not band magnitudes) are available. Each color
    is treated as an independent measurement: missing colors simply drop that
    dimension (no chaining), and error covariances are diagonal.

    The adaptive population correction requires a model fitted to band
    magnitudes. For colors as science data, it does not know the detected
    bands and the extinction law of the bands. All sources then share the
    population weights of the whole control field, for the extinction law of
    the control field (as with ``pattern_conditioned=False``).

    Parameters
    ----------
    colors : mapping of str to array
        Color measurements, one 1-d array per color; NaN = missing.
    errors : mapping of str to array
        1-sigma color errors, same keys and lengths. NaN, non-positive
        errors, and errors above 1000 mag mark the measurement as missing.
    reddening : mapping of str to float
        Reddening-vector component per color (e.g. ``{"J-H": 0.95}`` for
        E(J-H)/A_ref).
    coordinates : SkyCoord, optional
        Source coordinates; required for map building.
    """

    def __init__(
        self,
        colors: Mapping[str, np.ndarray],
        errors: Mapping[str, np.ndarray],
        reddening: Mapping[str, float],
        coordinates: SkyCoord | None = None,
    ) -> None:
        names = tuple(colors.keys())
        if len(names) < 1:
            raise ValueError("At least one color is required")
        if len(names) > _MAX_FEATURES:
            raise ValueError(f"At most {_MAX_FEATURES} colors are supported")
        for source, label in ((errors, "errors"), (reddening, "reddening")):
            missing = set(names) - set(source.keys())
            if missing:
                raise ValueError(f"Colors {sorted(missing)} missing from {label}")

        self._color_names = names
        values = _as_2d_float(colors, names).T
        errs = _as_2d_float(errors, names).T
        if errs.shape != values.shape:
            raise ValueError("Color and error arrays must have equal length")
        self._raw_values = values.copy()
        bad = ~(np.isfinite(values) & _valid_errors(errs))
        values = values.copy()
        values[bad] = np.nan
        self._colors = values
        self._color_errors = errs
        self._reddening = np.array(
            [float(reddening[n]) for n in names], dtype=np.float64
        )

        if coordinates is not None and len(coordinates) != values.shape[0]:
            raise ValueError("Coordinates must have one entry per source")
        self.coordinates = coordinates

    def _raw_color_values(self) -> np.ndarray:
        """Colors masked by value validity only (error columns ignored)."""
        return self._raw_values.copy()

    @property
    def color_errors(self) -> np.ndarray:
        """Color errors, shape (N, D)."""
        return self._color_errors.copy()

    def pattern_groups(self, min_dim: int = 1) -> list[PatternGroup]:
        observed = np.isfinite(self._colors)
        groups: list[PatternGroup] = []
        code = observed @ (1 << np.arange(self.n_colors, dtype=np.int64))
        for pattern_code in np.unique(code):
            color_idx = np.flatnonzero((pattern_code >> np.arange(self.n_colors)) & 1)
            if color_idx.size < min_dim:
                continue
            src_idx = np.flatnonzero(code == pattern_code)

            d = color_idx.size
            proj = np.zeros((d, self.n_colors), dtype=np.float64)
            proj[np.arange(d), color_idx] = 1.0

            values = self._colors[np.ix_(src_idx, color_idx)]
            errs = self._color_errors[np.ix_(src_idx, color_idx)]
            cov = np.zeros((src_idx.size, d, d), dtype=np.float64)
            cov[:, np.arange(d), np.arange(d)] = errs**2

            groups.append(
                PatternGroup(
                    key=tuple(int(c) for c in color_idx),
                    indices=src_idx,
                    projection=proj,
                    colors=values,
                    covariances=cov,
                )
            )
        return groups

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(colors={list(self._color_names)}, "
            f"n_sources={self.n_sources})"
        )
