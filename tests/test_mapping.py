import numpy as np
import pytest
from astropy.coordinates import SkyCoord

import pnicer
from pnicer import ExtinctionCatalog, ExtinctionMap
from pnicer.wcsgrid import distance_sky, skycoord2header

STD2FWHM = 2 * np.sqrt(2 * np.log(2))


def _small_catalog(rng, n=400, center=(210.0, -19.0), spread=0.3):
    lon = center[0] + rng.uniform(-spread, spread, n)
    lat = center[1] + rng.uniform(-spread, spread, n)
    coords = SkyCoord(l=lon, b=lat, frame="galactic", unit="deg")
    ext = rng.normal(0.5, 0.2, n)
    var = rng.uniform(0.01, 0.05, n)
    return ExtinctionCatalog(
        extinction=ext,
        variance=var,
        coordinates=coords,
        extinction_vector=np.array([2.5, 1.55, 1.0]),
    )


def _brute_force_pixel(catalog, plon, plat, bandwidth, nicest=False, alpha=1 / 3):
    """Independent reference computation for one gaussian-metric pixel."""
    r_mask = 3 * bandwidth
    lon = catalog.coordinates.spherical.lon.degree
    lat = catalog.coordinates.spherical.lat.degree
    dis = distance_sky(plon, plat, lon, lat)
    sel = dis <= r_mask
    grid = np.arange(-100, 100, 0.01)
    norm = np.trapezoid(np.exp(-0.5 * (grid / bandwidth) ** 2), grid)
    ws = np.exp(-0.5 * (dis[sel] / bandwidth) ** 2) / norm
    e, v = catalog.extinction[sel], catalog.variance[sel]
    wt = ws / v
    ext0 = np.nansum(wt * e) / np.nansum(wt)
    clip = np.abs(e - ext0) > 3 * np.nanstd(e)
    e, v, ws, wt = (np.where(clip, np.nan, x) for x in (e, v, ws, wt))
    if nicest:
        beta = np.log(10) * alpha * 1.0  # default nicest_k = 1.0
        boost = 10 ** (alpha * 1.0 * e)
        ws, wt = ws * boost, wt * boost
        cor = beta * np.nansum(wt * v) / np.nansum(wt)
        ext = np.nansum(wt * e) / np.nansum(wt) - cor
        # Propagated error: dA/de_n = p_n [1 + beta (e_n - A0) - beta^2 (v_n - vbar)]
        p = wt / np.nansum(wt)
        a0, vbar = np.nansum(p * e), np.nansum(p * v)
        grad = p * (1 + beta * (e - a0) - beta**2 * (v - vbar))
        var = np.nansum(grad**2 * v)
    else:
        ext = np.nansum(wt * e) / np.nansum(wt)
        var = np.nansum(wt**2 * v) / np.nansum(wt) ** 2
    return ext, var, np.sum(np.isfinite(wt * e)), np.nansum(ws)


class TestMapMath:
    @pytest.mark.parametrize("nicest", [False, True])
    def test_pixels_match_brute_force(self, rng, nicest):
        catalog = _small_catalog(rng)
        bw = 6 / 60
        emap = catalog.build_map(bandwidth=bw, metric="gaussian", nicest=nicest)
        from astropy.wcs import WCS

        wcs = WCS(emap.map_header)
        ny, nx = emap.shape
        for iy, ix in [(ny // 2, nx // 2), (ny // 3, 2 * nx // 3), (2, 2)]:
            plon, plat = wcs.wcs_pix2world([[ix, iy]], 0)[0]
            ext, var, num, rho = _brute_force_pixel(
                catalog, plon, plat, bw, nicest=nicest
            )
            if np.isnan(ext):
                assert np.isnan(emap.map_ext[iy, ix])
                continue
            assert np.isclose(emap.map_ext[iy, ix], ext, atol=1e-10)
            assert np.isclose(emap.map_var[iy, ix], var, atol=1e-12)
            assert emap.map_num[iy, ix] == num
            assert np.isclose(emap.map_rho[iy, ix], rho, atol=1e-10)

    def test_fwhm_scaling(self, rng):
        catalog = _small_catalog(rng)
        fwhm_map = catalog.build_map(bandwidth=5 / 60, metric="gaussian", use_fwhm=True)
        assert np.isclose(fwhm_map.prime_header["BWIDTH"], (5 / 60) / STD2FWHM)

    def test_average_and_median_metrics(self, rng):
        catalog = _small_catalog(rng)
        for metric in ("average", "median"):
            emap = catalog.build_map(bandwidth=6 / 60, metric=metric)
            finite = np.isfinite(emap.map_ext)
            assert finite.any()
            # Both are location estimates of a 0.5-mean field
            assert abs(np.nanmedian(emap.map_ext) - 0.5) < 0.1

    def test_quantity_bandwidth(self, rng):
        from astropy import units as u

        catalog = _small_catalog(rng)
        a = catalog.build_map(bandwidth=6 / 60, metric="gaussian")
        b = catalog.build_map(bandwidth=(6 / 60) * u.deg, metric="gaussian")
        np.testing.assert_array_equal(a.map_ext, b.map_ext)

    def test_requires_coordinates(self, rng):
        catalog = ExtinctionCatalog(
            extinction=np.array([0.5]), variance=np.array([0.01])
        )
        with pytest.raises(ValueError, match="coordinates"):
            catalog.build_map(bandwidth=0.1)

    def test_numpy_integer_sampling(self, rng):
        catalog = _small_catalog(rng, n=50)
        emap = catalog.build_map(bandwidth=6 / 60, sampling=np.int64(2))
        assert emap.shape[0] > 0

    def test_single_source_catalog(self, rng):
        """Degenerate extent must not crash (empty-bincount dtype, NAXIS>=1)."""
        catalog = ExtinctionCatalog(
            extinction=np.array([0.5]),
            variance=np.array([0.01]),
            coordinates=SkyCoord(l=[210.0], b=[-19.0], frame="galactic", unit="deg"),
        )
        emap = catalog.build_map(bandwidth=6 / 60, metric="gaussian")
        assert np.isfinite(emap.map_ext).sum() >= 1

    def test_nan_coordinates_tolerated(self, rng):
        catalog = _small_catalog(rng, n=100)
        lon = catalog.coordinates.spherical.lon.degree.copy()
        lat = catalog.coordinates.spherical.lat.degree.copy()
        lon[0] = np.nan
        lat[0] = np.nan
        bad_coord = ExtinctionCatalog(
            extinction=catalog.extinction,
            variance=catalog.variance,
            coordinates=SkyCoord(l=lon, b=lat, frame="galactic", unit="deg"),
            extinction_vector=catalog.extinction_vector,
        )
        emap = bad_coord.build_map(bandwidth=6 / 60, metric="gaussian")
        assert np.isfinite(emap.map_ext).any()


class TestNicestVariance:
    """The NICEST map variance is the propagated error of the estimator."""

    def test_alpha_zero_equals_nicer(self, rng):
        catalog = _small_catalog(rng)
        plain = catalog.build_map(bandwidth=6 / 60, nicest=False)
        nicest = catalog.build_map(bandwidth=6 / 60, nicest=True, alpha=0.0)
        np.testing.assert_allclose(nicest.map_ext, plain.map_ext, rtol=1e-12)
        np.testing.assert_allclose(nicest.map_var, plain.map_var, rtol=1e-12)

    def test_matches_finite_differences(self, rng):
        """Numerical gradient of the map value w.r.t. each input extinction."""
        n = 40
        coords = SkyCoord(
            l=210 + rng.normal(0, 0.003, n),
            b=-19 + rng.normal(0, 0.003, n),
            frame="galactic",
            unit="deg",
        )
        ext = rng.normal(1.5, 0.2, n)
        var = rng.uniform(0.01, 0.2, n)

        def build(e):
            return ExtinctionCatalog(e, var, coords).build_map(
                bandwidth=0.02, nicest=True, alpha=0.33
            )

        emap = build(ext)
        pix = np.unravel_index(np.argmax(emap.map_num), emap.shape)
        assert emap.map_num[pix] == n
        h = 1e-6
        grad = np.array(
            [
                (
                    build(ext + h * np.eye(n)[i]).map_ext[pix]
                    - build(ext - h * np.eye(n)[i]).map_ext[pix]
                )
                / (2 * h)
                for i in range(n)
            ]
        )
        assert np.isclose(emap.map_var[pix], np.sum(grad**2 * var), rtol=1e-6)

    def test_monte_carlo(self):
        """Scatter of maps from resampled inputs matches the variance the maps
        report (evaluated at the noisy inputs, as users obtain it)."""
        rng = np.random.default_rng(42)
        n = 3000
        coords = SkyCoord(
            l=210 + rng.uniform(-0.3, 0.3, n),
            b=-19 + rng.uniform(-0.3, 0.3, n),
            frame="galactic",
            unit="deg",
        )
        var = rng.uniform(0.01, 0.09, n)
        maps = [
            ExtinctionCatalog(1 + rng.normal(0, np.sqrt(var)), var, coords).build_map(
                bandwidth=0.1, nicest=True, alpha=0.33
            )
            for _ in range(150)
        ]
        scatter = np.nanvar([m.map_ext for m in maps], axis=0)
        reported = np.nanmean([m.map_var for m in maps], axis=0)
        assert 0.8 < np.nanmedian(scatter / reported) < 1.2


class TestNicestOptions:
    @pytest.mark.parametrize("metric", ["average", "median"])
    def test_rejected_where_not_implemented(self, rng, metric):
        """These metrics ignored the flag, but the header claimed NICEST."""
        with pytest.raises(ValueError, match="NICEST is not implemented"):
            _small_catalog(rng).build_map(bandwidth=0.1, metric=metric, nicest=True)

    def test_parameters_in_header(self, rng):
        emap = _small_catalog(rng).build_map(
            bandwidth=0.1, nicest=True, alpha=0.2, nicest_k=1.55
        )
        assert emap.prime_header["NICALPHA"] == 0.2
        assert emap.prime_header["NICK"] == 1.55


class TestMaskedCatalog:
    @pytest.mark.parametrize("masked", ["extinction", "variance"])
    def test_masked_entries_are_missing(self, masked):
        """The values underneath the mask entered the map."""
        from astropy.table import MaskedColumn

        values = {"extinction": [1.0, 100.0], "variance": [0.1, 0.1]}
        coords = SkyCoord([10.0, 10.0], [0.0, 0.0], unit="deg")
        for container in (np.ma.MaskedArray, MaskedColumn):
            data = dict(values)
            data[masked] = container(values[masked], mask=[False, True])
            catalog = ExtinctionCatalog(**data, coordinates=coords)
            assert np.isnan(getattr(catalog, masked)[1])
            emap = catalog.build_map(bandwidth=0.1)
            np.testing.assert_allclose(np.nanmax(emap.map_ext), 1.0)
            assert emap.map_num.max() == 1


class TestDensityPlane:
    @pytest.mark.parametrize("nicest", [False, True])
    def test_sources_without_estimate_excluded(self, rng, nicest):
        """A NaN extinction with finite variance must behave like a missing
        source: no contribution to rho, the weight sum, or the counts."""
        catalog = _small_catalog(rng)
        ext = catalog.extinction.copy()
        ext[::3] = np.nan  # variance stays finite on purpose
        with_nan = ExtinctionCatalog(ext, catalog.variance, catalog.coordinates)
        var = np.where(np.isfinite(ext), catalog.variance, np.nan)
        both_nan = ExtinctionCatalog(ext, var, catalog.coordinates)
        kw = {"bandwidth": 6 / 60, "nicest": nicest}
        a, b = with_nan.build_map(**kw), both_nan.build_map(**kw)
        np.testing.assert_allclose(a.map_ext, b.map_ext, rtol=1e-12)
        np.testing.assert_allclose(a.map_var, b.map_var, rtol=1e-12)
        np.testing.assert_allclose(a.map_rho, b.map_rho, rtol=1e-12)
        np.testing.assert_array_equal(a.map_num, b.map_num)


class TestKernelNormalization:
    @pytest.mark.parametrize("metric", ["gaussian", "epanechnikov", "triangular"])
    @pytest.mark.parametrize("bandwidth", [15 / 3600, 0.5])
    def test_unit_integral(self, metric, bandwidth):
        """The profile integrates to one, also for arcsecond bandwidths."""
        from scipy.integrate import trapezoid

        from pnicer.mapping import _kernel_weights

        x = np.linspace(-10 * bandwidth, 10 * bandwidth, 20001)
        weights = _kernel_weights(np.abs(x), metric, bandwidth)
        assert np.isclose(trapezoid(weights, x), 1.0, rtol=1e-5)


class TestTargetGrid:
    """Maps evaluated on the pixels of an existing image."""

    def test_own_header_reproduces_map(self, rng):
        catalog = _small_catalog(rng)
        reference = catalog.build_map(bandwidth=0.1, nicest=True)
        emap = catalog.build_map(
            bandwidth=0.1, nicest=True, header=reference.map_header
        )
        assert emap.shape == reference.shape
        for name in ("map_ext", "map_var", "map_num", "map_density", "map_neff"):
            np.testing.assert_allclose(
                getattr(emap, name), getattr(reference, name), rtol=1e-7
            )

    def test_other_frame_and_projection(self, rng, tmp_path):
        """An equatorial, rotated grid with a third axis for a Galactic
        catalog: pixels hold the value of the brute-force calculation."""
        from astropy.wcs import WCS

        catalog = _small_catalog(rng)
        center = SkyCoord(l=210.0, b=-19.0, frame="galactic", unit="deg").icrs
        wcs = WCS(naxis=3)
        wcs.wcs.ctype = ["RA---SIN", "DEC--SIN", "FREQ"]
        wcs.wcs.crval = [center.ra.deg, center.dec.deg, 1.0]
        wcs.wcs.crpix = [16.0, 11.0, 1.0]
        cos, sin = np.cos(0.3), np.sin(0.3)
        wcs.wcs.pc = [[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]]
        wcs.wcs.cdelt = [-0.01, 0.01, 1.0]
        wcs.array_shape = (1, 20, 30)
        header = wcs.to_header()
        header.insert(0, ("NAXIS", 3))
        for i, n in enumerate((30, 20, 1)):
            header.insert(i + 1, (f"NAXIS{i + 1}", n))

        emap = catalog.build_map(bandwidth=0.1, header=header)
        assert emap.shape == (20, 30)
        same = catalog.build_map(bandwidth=0.1, header=wcs)
        np.testing.assert_allclose(emap.map_ext, same.map_ext, rtol=1e-10)
        path = str(tmp_path / "map.fits")
        emap.save(path)
        out = WCS(ExtinctionMap.from_fits(path).map_header)
        for iy, ix in [(10, 15), (0, 0), (19, 4)]:
            pos = out.pixel_to_world(ix, iy).galactic
            if (iy, ix) == (10, 15):
                assert pos.separation(center).arcsec < 1e-3
            ext, var, num, _ = _brute_force_pixel(catalog, pos.l.deg, pos.b.deg, 0.1)
            assert np.isclose(emap.map_ext[iy, ix], ext, atol=1e-8)
            assert np.isclose(emap.map_var[iy, ix], var, atol=1e-10)
            assert emap.map_num[iy, ix] == num

    def test_sampling_unused(self, rng):
        catalog = _small_catalog(rng, n=50)
        reference = catalog.build_map(bandwidth=0.1)
        for sampling in (0, None):
            emap = catalog.build_map(
                bandwidth=0.1, sampling=sampling, header=reference.map_header
            )
            assert emap.shape == reference.shape
            assert "SAMPLING" not in emap.prime_header
            with pytest.raises(ValueError, match="Sampling factor"):
                catalog.build_map(bandwidth=0.1, sampling=sampling)

    @pytest.mark.parametrize("bandwidth", [0.0, -0.1, np.nan, np.inf])
    def test_invalid_bandwidth(self, rng, bandwidth):
        catalog = _small_catalog(rng, n=50)
        header = catalog.build_map(bandwidth=0.1).map_header
        for options in ({}, {"header": header}):
            with pytest.raises(ValueError, match="bandwidth must be"):
                catalog.build_map(bandwidth, **options)

    def test_grid_independent_of_catalog(self, rng):
        catalog = _small_catalog(rng)
        header = catalog.build_map(bandwidth=0.1).map_header
        part = ExtinctionCatalog(
            catalog.extinction[:50], catalog.variance[:50], catalog.coordinates[:50]
        )
        emap = part.build_map(bandwidth=0.1, header=header)
        assert emap.shape == (header["NAXIS2"], header["NAXIS1"])

    def test_invalid_targets(self, rng):
        from astropy.io import fits
        from astropy.wcs import WCS

        catalog = _small_catalog(rng, n=50)
        header = catalog.build_map(bandwidth=0.1).map_header
        with pytest.raises(ValueError, match="conflict with a target"):
            catalog.build_map(bandwidth=0.1, header=header, proj_code="CAR")
        with pytest.raises(ValueError, match="no celestial axes"):
            catalog.build_map(bandwidth=0.1, header=fits.Header())
        shapeless = WCS(naxis=2)
        shapeless.wcs.ctype = ["GLON-TAN", "GLAT-TAN"]
        with pytest.raises(ValueError, match="no shape"):
            catalog.build_map(bandwidth=0.1, header=shapeless)


class TestKernelSupport:
    @pytest.mark.parametrize("metric", ["epanechnikov", "triangular"])
    def test_only_sources_with_weight(self, rng, metric):
        """Sources beyond the kernel support must not count, nor widen the
        clipping scatter."""
        from astropy.wcs import WCS

        catalog = _small_catalog(rng)
        bw = 6 / 60
        emap = catalog.build_map(bandwidth=bw, metric=metric)
        iy, ix = (s // 2 for s in emap.shape)
        plon, plat = WCS(emap.map_header).wcs_pix2world([[ix, iy]], 0)[0]
        coords = catalog.coordinates
        dis = distance_sky(plon, plat, coords.l.deg, coords.b.deg)
        x = dis[dis < bw] / bw
        weights = 1 - x**2 if metric == "epanechnikov" else 1 - x
        ext, var = catalog.extinction[dis < bw], catalog.variance[dis < bw]
        weights = weights / var
        mean = np.sum(weights * ext) / np.sum(weights)
        keep = np.abs(ext - mean) <= 3 * np.std(ext)
        assert emap.map_num[iy, ix] == keep.sum()
        expected = np.sum((weights * ext)[keep]) / np.sum(weights[keep])
        assert np.isclose(emap.map_ext[iy, ix], expected, rtol=1e-10)

    def test_empty_support(self):
        """One source at 2 bandwidths: v2.1 counted it with zero weight."""
        from pnicer.mapping import _aggregate_kernel

        ext, _, num, rho, _ = _aggregate_kernel(
            np.array([0.5]),
            np.array([0.01]),
            np.array([0.0]),
            np.array([0]),
            1,
            nicest=False,
            alpha=0,
            k_lambda=1,
        )
        assert num[0] == 0
        assert np.isnan(ext[0]) and np.isnan(rho[0])


class TestDensityAndEffectiveNumber:
    @pytest.mark.parametrize("nicest", [False, True])
    @pytest.mark.parametrize(
        "metric",
        ["gaussian", "epanechnikov", "triangular", "uniform", "average", "median"],
    )
    def test_surface_density(self, rng, metric, nicest):
        """map_density is the number of sources per square degree."""
        if nicest and metric in ("average", "median"):
            pytest.skip("NICEST needs a kernel metric")
        catalog = _small_catalog(rng, n=40000)
        area = 0.6 * 0.6 * np.cos(np.radians(19.0))
        emap = catalog.build_map(bandwidth=0.05, metric=metric, nicest=nicest)
        ny, nx = emap.shape
        inner = emap.map_density[ny // 3 : 2 * ny // 3, nx // 3 : 2 * nx // 3]
        assert np.isclose(inner.mean(), 40000 / area, rtol=0.03)

    @pytest.mark.parametrize("nicest", [False, True])
    def test_effective_number(self, rng, nicest):
        """Equal weights give the source count, dominant sources reduce it."""
        from pnicer.mapping import _aggregate_kernel

        def neff(ext, var):
            pix = np.zeros(ext.size, dtype=np.int64)
            return _aggregate_kernel(
                ext, var, np.ones(4), pix, 2, nicest=nicest, alpha=1 / 3, k_lambda=1
            )[4]

        equal, one_precise = np.full(4, 0.04), np.array([1e-6, 0.04, 0.04, 0.04])
        np.testing.assert_allclose(neff(np.full(4, 0.5), equal), [4, 0])
        assert np.isclose(neff(np.full(4, 0.5), one_precise)[0], 1, rtol=1e-3)
        if nicest:
            weight = 10 ** (np.array([0, 0, 0, 0.5]) / 3)
            expected = weight.sum() ** 2 / np.sum(weight**2)
            ext = np.array([0.0, 0.0, 0.0, 0.5])
            assert np.isclose(neff(ext, equal)[0], expected)

    def test_reads_files_without_planes(self, rng, tmp_path):
        from astropy.io import fits

        emap = _small_catalog(rng).build_map(bandwidth=6 / 60)
        path, old = tmp_path / "new.fits", tmp_path / "old.fits"
        emap.save(str(path))
        loaded = ExtinctionMap.from_fits(str(path))
        np.testing.assert_array_equal(loaded.map_density, emap.map_density)
        np.testing.assert_array_equal(loaded.map_neff, emap.map_neff)
        with fits.open(path) as hdul:
            fits.HDUList([h.copy() for h in hdul[:5]]).writeto(old)
        assert ExtinctionMap.from_fits(str(old)).map_density is None


class TestBlocks:
    """Pixels are processed in blocks of a bounded number of pairs."""

    @pytest.mark.parametrize(
        "options",
        [
            {"nicest": True},
            {"nicest": True, "clip": None},
            {"metric": "average"},
            {"metric": "median"},
        ],
    )
    def test_block_size_invariance(self, rng, monkeypatch, options):
        from pnicer import mapping

        catalog = _small_catalog(rng, n=3000)
        reference = catalog.build_map(bandwidth=0.1, **options)
        for max_pairs in (1, 1234):
            monkeypatch.setattr(mapping, "_MAX_PAIRS", max_pairs)
            emap = catalog.build_map(bandwidth=0.1, **options)
            for name, value in vars(reference).items():
                if isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(getattr(emap, name), value)

    def test_pairs_bounded(self, rng, monkeypatch):
        """Sources without an estimate are not searched, and no block holds
        more pairs than allowed."""
        from pnicer import mapping

        sizes = []
        original = mapping.distance_sky
        monkeypatch.setattr(
            mapping,
            "distance_sky",
            lambda *args: sizes.append(args[0].size) or original(*args),
        )
        monkeypatch.setattr(mapping, "_MAX_PAIRS", 20_000, raising=False)
        catalog = _small_catalog(rng, n=10_000)
        catalog.build_map(bandwidth=0.1)
        assert len(sizes) > 1 and max(sizes) <= 20_000
        n_pairs = sum(sizes)
        sizes.clear()
        catalog.extinction[::2] = np.nan
        catalog.build_map(bandwidth=0.1)
        assert sum(sizes) < 0.6 * n_pairs


class TestCoordinates:
    def test_all_sky_map(self, rng):
        """Corners of the AIT projection have no sky position."""
        lon, z = rng.uniform(0, 360, 3000), rng.uniform(-1, 1, 3000)
        coords = SkyCoord(lon, np.degrees(np.arcsin(z)), frame="galactic", unit="deg")
        emap = ExtinctionCatalog(np.ones(3000), np.ones(3000), coords).build_map(5.0)
        assert "AIT" in emap.map_header["CTYPE1"]
        assert np.isnan(emap.map_ext[0, 0]) and np.isnan(emap.map_density[0, 0])
        ny, nx = emap.shape
        assert np.isclose(emap.map_ext[ny // 2, nx // 2], 1.0)

    @staticmethod
    def _source_pixels(emap, coords):
        from astropy.wcs import WCS

        x, y = WCS(emap.map_header).wcs_world2pix(
            coords.spherical.lon.deg, coords.spherical.lat.deg, 0
        )
        return np.round(y).astype(int), np.round(x).astype(int)

    @pytest.mark.parametrize("field", ["one-sided", "all-sky", "off-center"])
    def test_wide_grids_contain_all_sources(self, rng, field):
        """The extent was taken from the data, the position was not."""
        if field == "one-sided":
            lon, lat = np.array([0.0, 0, 0, 145]), np.zeros(4)
        else:
            lon = rng.uniform(0, 360 if field == "all-sky" else 230, 2000)
            lat = np.degrees(np.arcsin(rng.uniform(-1, 1, 2000)))
            if field == "off-center":
                lat = np.abs(lat)
        coords = SkyCoord(lon, lat, unit="deg")
        ext = np.arange(lon.size) % 2 + 1.0
        emap = ExtinctionCatalog(ext, np.ones(lon.size), coords).build_map(4.0)
        assert "AIT" in emap.map_header["CTYPE1"]
        iy, ix = self._source_pixels(emap, coords)
        assert ix.min() >= 0 and ix.max() < emap.shape[1]
        assert iy.min() >= 0 and iy.max() < emap.shape[0]
        # Centers of pixels at the rim of the projection have no position
        on_sky = np.isfinite(emap.map_density[iy, ix])
        assert on_sky.mean() > 0.95
        assert np.all(emap.map_num[iy, ix][on_sky] > 0)

    def test_field_too_wide_for_projection(self):
        """Sources beyond the hemisphere of the default projection."""
        coords = SkyCoord([0.0, 0.0, 0.0, 115.0, np.nan], np.zeros(5), unit="deg")
        catalog = ExtinctionCatalog(np.ones(5), np.ones(5), coords)
        with pytest.raises(ValueError, match=r"1 sources .* TAN.*proj_code"):
            catalog.build_map(4.0)
        emap = catalog.build_map(4.0, proj_code="ZEA")
        iy, ix = self._source_pixels(emap, coords[:4])
        assert np.all(emap.map_num[iy, ix] > 0)

    @pytest.mark.parametrize("sampling", [1, 2, 3])
    @pytest.mark.parametrize("lon", [[0.0], [0.0, 1.9], [0.0, 2.0], [0.0, 0.0, 3.0]])
    def test_small_grids_contain_all_sources(self, lon, sampling):
        """Sources at the rim of a small field were in no pixel, and a single
        source on the corner of its pixel."""
        coords = SkyCoord(lon, np.zeros(len(lon)), unit="deg")
        catalog = ExtinctionCatalog(
            np.arange(1.0, len(lon) + 1), np.ones(len(lon)), coords
        )
        for metric in ("average", "median"):
            emap = catalog.build_map(2.0, metric=metric, sampling=sampling)
            iy, ix = self._source_pixels(emap, coords)
            assert ix.min() >= 0 and ix.max() < emap.shape[1]
            assert iy.min() >= 0 and iy.max() < emap.shape[0]
            assert np.all(emap.map_num[iy, ix] > 0)

    def test_margin_of_random_fields(self, rng):
        from astropy.wcs import WCS

        for _ in range(200):
            size = rng.uniform(0, 3)
            coords = SkyCoord(
                210 + rng.uniform(0, size, 5), rng.uniform(0, size, 5), unit="deg"
            )
            header = skycoord2header(coords, pixsize=rng.uniform(0.05, 1))
            pixels = np.array(WCS(header).world_to_pixel(coords))
            shape = np.array([[header["NAXIS1"]], [header["NAXIS2"]]])
            assert np.all((pixels > -0.5) & (pixels < shape - 0.5))

    @pytest.mark.parametrize(
        "lat, naxis, crpix",
        [
            # As in version 2.1
            (0.85, (35, 10), (16.33183274205, 4.91779424207)),
            # Was (35, 11) with CRPIX2 = 5.168: one more row, same pixels
            (1.0, (35, 12), (16.33181015804, 6.16790122136)),
        ],
    )
    def test_grid_only_enlarged_if_necessary(self, lat, naxis, crpix):
        coords = SkyCoord([10.0, 12.0, 13.3], [0.0, lat, 0.4], unit="deg")
        header = skycoord2header(coords, pixsize=0.1)
        assert (header["NAXIS1"], header["NAXIS2"]) == naxis
        np.testing.assert_allclose((header["CRPIX1"], header["CRPIX2"]), crpix)

    @pytest.mark.parametrize("lon", [[20.0, 200.0], [10.0, 100.0, 190.0, 280.0]])
    def test_undefined_center(self, lon):
        """The center was the direction of a roundoff error, and the grid had
        2e18 columns."""
        coords = SkyCoord(lon, np.zeros(len(lon)), unit="deg")
        catalog = ExtinctionCatalog(np.ones(len(lon)), np.ones(len(lon)), coords)
        emap = catalog.build_map(4.0)
        assert "AIT" in emap.map_header["CTYPE1"] and emap.shape[1] < 200
        iy, ix = self._source_pixels(emap, coords)
        assert np.all(emap.map_num[iy, ix] > 0)

    def test_grid_too_large(self):
        coords = SkyCoord([0.0, 179.99], [0.0, 0.0], unit="deg")
        catalog = ExtinctionCatalog(np.ones(2), np.ones(2), coords)
        with pytest.raises(ValueError, match=r"pixels of 0.0005 degrees.*proj_code"):
            catalog.build_map(0.001)

    @pytest.mark.parametrize("lon", [[], [np.nan, np.nan]])
    def test_no_positions(self, lon):
        coords = SkyCoord(lon, lon, unit="deg")
        with pytest.raises(ValueError, match="No finite coordinates"):
            skycoord2header(coords)

    def test_masked_coordinates(self, rng):
        """Masked positions are missing, on both kinds of pixel grids."""
        from astropy import units as u
        from astropy.utils.masked import Masked

        catalog = _small_catalog(rng)
        lon, lat = catalog.coordinates.l.deg, catalog.coordinates.b.deg
        mask = np.arange(400) % 4 == 0
        lon_hidden = np.where(mask, 0.0, lon)
        maps = []
        for coords in (
            SkyCoord(
                Masked(lon_hidden * u.deg, mask=mask),
                Masked(lat * u.deg, mask=mask),
                frame="galactic",
            ),
            SkyCoord(np.where(mask, np.nan, lon), lat, frame="galactic", unit="deg"),
        ):
            masked = ExtinctionCatalog(catalog.extinction, catalog.variance, coords)
            maps.append(masked.build_map(bandwidth=6 / 60))
            maps.append(masked.build_map(bandwidth=0.1, header=maps[0].map_header))
        assert maps[0].shape == maps[2].shape and maps[0].map_num.sum() > 0
        for a, b in ((0, 2), (1, 3)):
            np.testing.assert_array_equal(maps[a].map_ext, maps[b].map_ext)
            np.testing.assert_array_equal(maps[a].map_num, maps[b].map_num)

    def test_distances_ignored(self, rng):
        """Coordinates with distances must give the same map as without."""
        from astropy import units as u

        catalog = _small_catalog(rng)
        lon, lat = catalog.coordinates.l, catalog.coordinates.b
        distance = rng.uniform(50, 5000, 400) * u.pc
        with_distance = ExtinctionCatalog(
            catalog.extinction,
            catalog.variance,
            SkyCoord(lon, lat, distance, frame="galactic"),
        )
        plain = catalog.build_map(bandwidth=6 / 60)
        emap = with_distance.build_map(bandwidth=6 / 60)
        assert emap.map_header["CRVAL1"] == plain.map_header["CRVAL1"]
        assert np.isfinite(plain.map_ext).any()
        np.testing.assert_allclose(emap.map_ext, plain.map_ext, rtol=1e-12)


class TestClippingOptions:
    @staticmethod
    def _one_pixel(ext, var, weights, nicest=False, **kwargs):
        from pnicer.mapping import _aggregate_kernel

        ext, var = np.asarray(ext, dtype=float), np.asarray(var, dtype=float)
        pix = np.zeros(ext.size, dtype=np.int64)
        weights = np.broadcast_to(np.asarray(weights, dtype=float), ext.shape)
        result = _aggregate_kernel(
            ext, var, weights, pix, 1, nicest=nicest, alpha=1 / 3, k_lambda=1, **kwargs
        )
        return result[0][0], result[2][0]

    def test_precise_foreground_star(self, rng):
        """One precise star at A = 0 among 20 background stars at A = 2."""
        ext = np.append(rng.normal(2.0, 0.1, 20), 0.0)
        var = np.append(np.full(20, 0.3**2), 0.02**2)
        weights = np.append(np.full(20, np.exp(-0.5 * 1.5**2)), 1.0)
        value, num = self._one_pixel(ext, var, weights)
        assert num == 1 and value == 0.0  # legacy: all background stars lost
        assert self._one_pixel(ext, var, weights, clip=None)[1] == 21
        # The rejected background stars lie above the mean
        assert self._one_pixel(ext, var, weights, clip_side="low")[1] == 21
        assert self._one_pixel(ext, var, weights, clip_side="high")[1] == 1

    def test_rare_high_extinction_star(self):
        """99 stars at A = 0.2 and one behind a filament at A = 1.2."""
        ext, var = np.append(np.full(99, 0.2), 1.2), np.full(100, 0.03**2)
        assert self._one_pixel(ext, var, 1.0, nicest=True)[1] == 99
        assert self._one_pixel(ext, var, 1.0, clip_side="high")[1] == 99
        boost = 10 ** (1 / 3)
        beta = np.log(10) / 3
        expected = (99 * 0.2 + boost * 1.2) / (99 + boost) - beta * 0.03**2
        for options in ({"clip": None}, {"clip_side": "low"}, {"clip_sigma": 11.0}):
            value, num = self._one_pixel(ext, var, 1.0, nicest=True, **options)
            assert num == 100
            assert np.isclose(value, expected, rtol=1e-12)

    def test_build_map(self, rng):
        """Options reach the aggregation and the header; default is v2.1."""
        catalog = _small_catalog(rng)
        ext = catalog.extinction.copy()
        ext[::20] = 5.0
        catalog = ExtinctionCatalog(ext, catalog.variance, catalog.coordinates)
        default = catalog.build_map(bandwidth=0.1)
        legacy = catalog.build_map(
            bandwidth=0.1, clip="legacy", clip_sigma=3, clip_side="both"
        )
        np.testing.assert_array_equal(default.map_ext, legacy.map_ext)
        none = catalog.build_map(bandwidth=0.1, clip=None)
        assert np.all(none.map_num >= default.map_num)
        assert none.map_num.sum() > default.map_num.sum()
        assert none.prime_header["CLIP"] == "none"
        assert "CLIPSIG" not in none.prime_header
        for metric in ("gaussian", "average"):
            kwargs = {"bandwidth": 0.1, "metric": metric, "clip_sigma": 2.0}
            low = catalog.build_map(**kwargs, clip_side="low")
            both = catalog.build_map(**kwargs)
            assert low.map_num.sum() > both.map_num.sum()
            assert low.prime_header["CLIP"] == "legacy"
            assert low.prime_header["CLIPSIG"] == 2.0
            assert low.prime_header["CLIPSIDE"] == "low"

    def test_median_ignores_options(self, rng):
        catalog = _small_catalog(rng)
        default = catalog.build_map(bandwidth=0.1, metric="median")
        other = catalog.build_map(
            bandwidth=0.1, metric="median", clip_sigma=0.1, clip_side="low"
        )
        np.testing.assert_array_equal(other.map_ext, default.map_ext)
        np.testing.assert_array_equal(other.map_num, default.map_num)
        assert other.prime_header["CLIP"] == "none"

    @pytest.mark.parametrize(
        "options, match",
        [
            ({"clip": "robust"}, "clip must be"),
            ({"clip_side": None}, "clip_side must be"),
            ({"clip_sigma": 0.0}, "clip_sigma must be"),
            ({"clip_sigma": np.nan}, "clip_sigma must be"),
            ({"clip_sigma": np.inf}, "clip_sigma must be"),
            ({"clip_sigma": None}, "clip_sigma must be"),
            ({"clip_side": None}, "clip_side must be"),
        ],
    )
    def test_invalid_options(self, rng, options, match):
        with pytest.raises(ValueError, match=match):
            _small_catalog(rng, n=20).build_map(bandwidth=0.1, **options)

    @pytest.mark.parametrize("inactive", [{"clip": None}, {"metric": "median"}])
    @pytest.mark.parametrize("values", [(None, None), (0, "x"), (np.nan, "both")])
    def test_unused_options(self, rng, inactive, values):
        """The threshold and the side only matter if there is clipping."""
        catalog = _small_catalog(rng, n=20)
        sigma, side = values
        emap = catalog.build_map(0.1, clip_sigma=sigma, clip_side=side, **inactive)
        np.testing.assert_array_equal(
            emap.map_ext, catalog.build_map(0.1, **inactive).map_ext
        )
        assert "CLIPSIG" not in emap.prime_header


class TestClippingRoundoff:
    """Zero scatter must not clip sources through floating-point roundoff."""

    @pytest.mark.parametrize("metric", ["gaussian", "average"])
    @pytest.mark.parametrize("n_per_pixel", [1, 2, 50])
    def test_no_source_lost(self, rng, metric, n_per_pixel):
        from pnicer.mapping import _aggregate_average, _aggregate_kernel

        n_pixels = 2000
        pix = np.repeat(np.arange(n_pixels), n_per_pixel)
        ext = np.repeat(rng.normal(0.5, 0.3, n_pixels), n_per_pixel)
        var = rng.uniform(0.01, 0.1, pix.size)
        if metric == "average":
            result = _aggregate_average(ext, var, pix, n_pixels)
        else:
            weights = rng.uniform(0.1, 1.0, pix.size)
            result = _aggregate_kernel(
                ext, var, weights, pix, n_pixels, nicest=False, alpha=0, k_lambda=1
            )
        np.testing.assert_array_equal(result[2], n_per_pixel)
        np.testing.assert_allclose(result[0], ext[::n_per_pixel], rtol=1e-12)

    @pytest.mark.parametrize("value", [1.5, 0.7])
    def test_many_sources_in_one_pixel(self, value):
        """The error of the summed weights exceeded any fixed tolerance, and
        all sources were rejected."""
        from pnicer.mapping import _clip

        n = 5_000_000
        clipped = _clip(
            np.full(n, value),
            np.full(n, 0.1),
            np.zeros(n, dtype=np.int64),
            1,
            clip="legacy",
            clip_sigma=3.0,
            clip_side="both",
        )
        assert not clipped.any()


class TestAverageVariance:
    def test_invalid_entries(self):
        """Variances of sources that are not averaged must not enter the map
        variance; unknown variances of averaged sources make it unknown."""
        from pnicer.mapping import _aggregate_average

        nan = np.nan
        ext = np.array([0.5, nan, 0.4, 0.6, 0.4, 0.6, 0.5, 0.4, 0.6])
        var = np.array([0.1, nan, 0.1, nan, 0.1, 0.0, -1.0, 0.1, 0.3])
        pix = np.array([0, 0, 1, 1, 2, 2, 3, 4, 4])
        map_ext, map_var, num, *_ = _aggregate_average(ext, var, pix, 6)
        np.testing.assert_allclose(map_ext, [0.5, 0.5, 0.5, 0.5, 0.5, nan])
        np.testing.assert_allclose(map_var, [0.1, nan, 0.025, nan, 0.1, nan])
        np.testing.assert_array_equal(num, [1, 2, 2, 1, 2, 0])

    def test_clipped_source_without_variance(self):
        """Only the variances of the averaged sources matter."""
        from pnicer.mapping import _aggregate_average

        ext = np.append(np.tile([0.4, 0.6], 10), 9.0)
        var = np.append(np.full(20, 0.1), np.nan)
        _, map_var, num, *_ = _aggregate_average(ext, var, np.zeros(21, int), 1)
        assert num[0] == 20
        np.testing.assert_allclose(map_var, 0.1 / 20)


class TestMedianVariance:
    def test_matches_scatter_of_medians(self, rng):
        from pnicer.mapping import _aggregate_median

        n_pixels, n = 4000, 60
        pix = np.repeat(np.arange(n_pixels), n)
        ext = rng.normal(0.5, 0.3, pix.size)
        map_ext, map_var, *_ = _aggregate_median(ext, None, pix, n_pixels)
        assert np.isclose(np.sqrt(np.mean(map_var)), np.std(map_ext), rtol=0.05)

    @pytest.mark.parametrize("n, ratio", [(2, 1.73), (5, 1.0), (10, 1.08), (30, 1.04)])
    def test_documented_accuracy(self, rng, n, ratio):
        """Mean variance relative to the true one for few sources."""
        from pnicer.mapping import _aggregate_median

        n_pixels = 20000
        ext = rng.normal(0.5, 0.3, n_pixels * n)
        pix = np.repeat(np.arange(n_pixels), n)
        map_ext, map_var, *_ = _aggregate_median(ext, None, pix, n_pixels)
        assert np.isclose(np.mean(map_var) / np.var(map_ext), ratio, atol=0.1)

    def test_single_source_has_no_scatter(self):
        from pnicer.mapping import _aggregate_median

        map_ext, map_var, num, *_ = _aggregate_median(
            np.array([0.5]), None, np.array([0]), 1
        )
        assert map_ext[0] == 0.5 and num[0] == 1
        assert np.isnan(map_var[0])


class TestFitsRoundTrip:
    def test_save_and_load(self, rng, tmp_path):
        emap = _small_catalog(rng).build_map(bandwidth=6 / 60)
        path = str(tmp_path / "map.fits")
        emap.save(path)
        loaded = ExtinctionMap.from_fits(path)
        np.testing.assert_array_equal(loaded.map_ext, emap.map_ext)
        np.testing.assert_array_equal(loaded.map_var, emap.map_var)
        np.testing.assert_array_equal(loaded.map_num, emap.map_num)
        assert loaded.prime_header["PNICER"] == pnicer.__version__
        assert loaded.prime_header["METRIC"] == "gaussian"
        assert loaded.prime_header["NICEST"] is False


class TestLegacyRegression:
    """Maps against the frozen legacy baselines.

    Differences are expected and bounded: legacy capped neighbors with a
    k-NN heuristic (its own TODO flagged sources beyond the cap); the new
    code uses an exact radius query. Central values agree to numerical
    precision; the tail reflects legacy's missing neighbors in dense pixels.
    """

    def test_nicer_map(self, orion, legacy_control, baseline_dir):
        from astropy.io import fits

        emap = orion.nicer(legacy_control).build_map(
            bandwidth=5 / 60, metric="gaussian", use_fwhm=True
        )
        with fits.open(baseline_dir / "map_nicer_gauss.fits") as hdul:
            legacy_ext = hdul[1].data
        assert emap.shape == legacy_ext.shape
        both = np.isfinite(emap.map_ext) & np.isfinite(legacy_ext)
        diff = np.abs(emap.map_ext[both] - legacy_ext[both])
        assert np.median(diff) < 1e-4
        assert np.percentile(diff, 95) < 0.02
        assert np.mean(diff < 0.05) > 0.99

    def test_nicest_map_from_legacy_catalog(self, orion, baseline_dir):
        """NICEST correction against the legacy map, using the frozen legacy
        per-source estimates as input so the correction math is isolated
        (this is the test that catches a missing beta factor)."""
        from astropy.io import fits

        base = np.load(baseline_dir / "pnicer_color_science_run1.npz")
        catalog = ExtinctionCatalog(
            extinction=base["extinction"].astype(np.float64),
            variance=base["variance"].astype(np.float64),
            coordinates=orion.coordinates,
            extinction_vector=orion.extinction_vector,
        )
        # Legacy derived k implicitly from the color reddening vector
        # (max([0.95, 0.55]) for the 2017 setup); pass it explicitly
        emap = catalog.build_map(
            bandwidth=5 / 60,
            metric="gaussian",
            use_fwhm=True,
            nicest=True,
            nicest_k=0.95,
        )
        with fits.open(baseline_dir / "map_pnicer_gauss_nicest.fits") as hdul:
            legacy_ext = hdul[1].data
        both = np.isfinite(emap.map_ext) & np.isfinite(legacy_ext)
        diff = np.abs(emap.map_ext[both] - legacy_ext[both])
        assert np.median(diff) < 1e-3
        assert np.percentile(diff, 95) < 0.02
