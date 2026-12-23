"""WCS scaffolding for map construction and small spherical-geometry helpers."""

from __future__ import annotations

import numpy as np
from astropy import wcs
from astropy.coordinates import ICRS, Galactic, SkyCoord
from astropy.io import fits

from pnicer.photometry import _fill_masked

__all__ = [
    "centroid_sphere",
    "data2grid",
    "distance_sky",
    "header2grid",
    "lonlat_degrees",
    "skycoord2header",
    "unit_vectors",
]

_MAX_PIXELS = 1 << 31  # of automatic grids; a map takes about 100 bytes for each


def distance_sky(
    lon1: np.ndarray, lat1: np.ndarray, lon2: np.ndarray, lat2: np.ndarray
) -> np.ndarray:
    """Great-circle (haversine) distance between positions, all in degrees."""
    l1, l2 = np.radians(lon1), np.radians(lon2)
    b1, b2 = np.radians(lat1), np.radians(lat2)
    dis = 2.0 * np.arcsin(
        np.sqrt(
            np.sin((b1 - b2) / 2.0) ** 2
            + np.cos(b1) * np.cos(b2) * np.sin((l1 - l2) / 2.0) ** 2
        )
    )
    return np.degrees(dis)


def unit_vectors(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Cartesian unit vectors, shape (N, 3), of positions in degrees."""
    lon, lat = np.radians(lon), np.radians(lat)
    return np.column_stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    )


def lonlat_degrees(skycoord: SkyCoord) -> tuple[np.ndarray, np.ndarray]:
    """Longitudes and latitudes in degrees; NaN for masked positions."""
    spherical = skycoord.spherical
    return _fill_masked(spherical.lon.degree), _fill_masked(spherical.lat.degree)


def centroid_sphere(skycoord: SkyCoord) -> SkyCoord:
    """Centroid of coordinates on the unit sphere (distances are ignored)."""
    lon, lat = lonlat_degrees(skycoord)
    good = np.isfinite(lon) & np.isfinite(lat)
    mean = unit_vectors(lon[good], lat[good]).mean(axis=0)
    mean /= np.sqrt(np.sum(mean**2))
    lon = np.arctan2(mean[1], mean[0])
    if lon < 0:
        lon += 2.0 * np.pi
    lat = np.arcsin(mean[2])
    return SkyCoord(lon, lat, frame=skycoord.frame, unit="rad")


def _axis_size(pixels: np.ndarray, enlarge: float) -> tuple[int, float]:
    """Number of pixels and CRPIX for an axis enclosing the positions `pixels`,
    which are given relative to the reference pixel."""
    low, high = pixels.min(), pixels.max()
    naxis = max(int(np.ceil(high - np.floor(low)) * enlarge), 1)
    crpix = naxis / 2 - (low + high) / 2
    # This legacy center is half a pixel too low, since pixel n extends from
    # n - 0.5 to n + 0.5. Without a sufficient margin, sources then lie on the
    # rim of the first pixel or up to half a pixel outside
    if enlarge >= 1 and low + crpix < 0.5 + 1e-6:
        if naxis == 1 and high - low < 1 - 1e-6:
            crpix += 0.5
        else:
            naxis += 1
            crpix += 1.0
    return naxis, crpix


def skycoord2header(
    skycoord: SkyCoord,
    proj_code: str = "TAN",
    pixsize: float = 1 / 3600,
    rotation: float = 0.0,
    enlarge: float = 1.05,
    **kwargs,
) -> fits.Header:
    """Build a FITS WCS header enclosing the given coordinates.

    Fields extending more than 100 degrees from their center, or without a
    defined center (e.g. two opposite positions), use an all-sky projection
    (AIT unless MOL or CAR is given) centered on (0, 0). Every source lies
    within a pixel, unless `enlarge` is below 1. A grid with more than 2^31
    pixels raises an error.

    Parameters
    ----------
    skycoord : SkyCoord
        Coordinates to enclose.
    proj_code : str
        WCS projection code (e.g. "TAN", "AIT", "CAR").
    pixsize : float
        Pixel size in degrees.
    rotation : float
        Rotation angle of the projection in degrees.
    enlarge : float
        Field-size enlargement factor.
    **kwargs
        Additional header cards (e.g. ``pv2_1=-30``).
    """
    # NaN positions are common in real catalogs
    lon, lat = lonlat_degrees(skycoord)
    finite = np.isfinite(lon) & np.isfinite(lat)
    if not np.any(finite):
        raise ValueError("No finite coordinates to build a WCS grid from")
    centroid = centroid_sphere(skycoord)
    separation = _fill_masked(skycoord.separation(centroid).degree)[finite]
    # The mean cosine is the length of the mean unit vector, whose direction is
    # only roundoff if it vanishes
    undefined = np.mean(np.cos(np.radians(separation))) < 1e-6
    allsky = bool(undefined or np.max(separation) > 100)

    if allsky and proj_code not in ("AIT", "MOL", "CAR"):
        proj_code = "AIT"

    if isinstance(skycoord.frame, ICRS):
        ctype1, ctype2 = f"RA{proj_code:->6}", f"DEC{proj_code:->5}"
    elif isinstance(skycoord.frame, Galactic):
        ctype1, ctype2 = f"GLON{proj_code:->4}", f"GLAT{proj_code:->4}"
    else:
        raise ValueError(f"Frame {skycoord.frame.name} not supported")

    crval1 = 0.0 if allsky else centroid.spherical.lon.deg
    crval2 = 0.0 if allsky else centroid.spherical.lat.deg
    rot = np.deg2rad(rotation)

    header = fits.Header()
    header["NAXIS"] = 2
    header["CTYPE1"], header["CTYPE2"] = ctype1, ctype2
    header["CRVAL1"], header["CRVAL2"] = round(crval1, 7), round(crval2, 7)
    header["CUNIT1"] = header["CUNIT2"] = "deg"
    # Sign convention matching the legacy implementation (longitude
    # increases leftward); rotation only enters off-diagonal terms.
    header["CD1_1"] = round(-pixsize * np.cos(rot), 7)
    header["CD1_2"] = round(-pixsize * np.sin(rot), 7)
    header["CD2_1"] = round(-pixsize * np.sin(rot), 7)
    header["CD2_2"] = round(pixsize * np.cos(rot), 7)
    header["COORDSYS"] = skycoord.frame.name
    for key, value in kwargs.items():
        header[key.upper()] = value

    # Determine the extent of the data in this projection
    x, y = wcs.WCS(header).wcs_world2pix(lon[finite], lat[finite], 1)
    outside = ~(np.isfinite(x) & np.isfinite(y))
    if np.any(outside):
        raise ValueError(
            f"{outside.sum()} sources cannot be projected with {proj_code}, since "
            "the field is too wide. Use another projection, for instance "
            "proj_code='ZEA', or define the grid with header="
        )
    naxis1, crpix1 = _axis_size(x, enlarge)
    naxis2, crpix2 = _axis_size(y, enlarge)
    if naxis1 * naxis2 > _MAX_PIXELS:
        raise ValueError(
            f"The map grid would have {naxis1} x {naxis2} pixels of {pixsize:.3g} "
            "degrees. Use larger pixels (a larger bandwidth or a smaller sampling "
            "factor), or a projection suited to the size of the field, for "
            "instance proj_code='ZEA'"
        )

    header["NAXIS1"], header["NAXIS2"] = naxis1, naxis2
    header["CRPIX1"], header["CRPIX2"] = crpix1, crpix2
    return header


def data2grid(
    skycoord: SkyCoord,
    proj_code: str = "TAN",
    pixsize: float = 5.0 / 60,
    **kwargs,
) -> tuple[fits.Header, np.ndarray, np.ndarray]:
    """Build a WCS pixel grid covering the given coordinates.

    Returns
    -------
    header : fits.Header
    lon, lat : ndarray, shape (NAXIS2, NAXIS1)
        World coordinates of the pixel centers, in degrees.
    """
    header = skycoord2header(
        skycoord=skycoord, proj_code=proj_code, pixsize=pixsize, **kwargs
    )
    grid_wcs = wcs.WCS(header=header)
    xv, yv = np.meshgrid(np.arange(header["NAXIS1"]), np.arange(header["NAXIS2"]))
    lon, lat = grid_wcs.wcs_pix2world(xv, yv, 0)
    return header, lon, lat


def header2grid(
    target: fits.Header | wcs.WCS, frame
) -> tuple[fits.Header, np.ndarray, np.ndarray]:
    """Pixel centers of an existing image grid in a given coordinate frame.

    Parameters
    ----------
    target : fits.Header or WCS
        Celestial grid with a defined shape (NAXISn cards, or
        ``WCS.array_shape``). Additional axes are ignored.
    frame : astropy frame
        Frame of the returned coordinates.

    Returns
    -------
    header : fits.Header
        Two-dimensional celestial WCS header of the grid.
    lon, lat : ndarray, shape (NAXIS2, NAXIS1)
        Pixel centers in `frame`, in degrees; NaN outside the projection.
    """
    grid_wcs = target if isinstance(target, wcs.WCS) else wcs.WCS(target)
    if not grid_wcs.has_celestial:
        raise ValueError("The target grid has no celestial axes")
    grid_wcs = grid_wcs.celestial
    if grid_wcs.array_shape is None:
        raise ValueError("The target grid has no shape (NAXIS1 and NAXIS2)")
    if grid_wcs.has_distortion:
        raise ValueError("Target grids with distortion terms are not supported")
    naxis2, naxis1 = grid_wcs.array_shape
    xv, yv = np.meshgrid(np.arange(naxis1), np.arange(naxis2))
    coords = grid_wcs.pixel_to_world(xv, yv).transform_to(frame)
    header = grid_wcs.to_header()
    header.insert(0, ("NAXIS", 2))
    header.insert(1, ("NAXIS1", naxis1))
    header.insert(2, ("NAXIS2", naxis2))
    return header, coords.spherical.lon.degree, coords.spherical.lat.degree
