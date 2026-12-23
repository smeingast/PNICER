import warnings

import numpy as np
import pytest

from pnicer import Colors, Photometry


@pytest.fixture(scope="module")
def nicer_catalog(orion, legacy_control):
    return orion.nicer(legacy_control)


class TestNicerRegression:
    """Regression against the frozen legacy v1.0 outputs."""

    def test_complete_sources_exact(self, nicer_catalog, orion, baseline_dir):
        base = np.load(baseline_dir / "nicer_science.npz")
        complete = orion.observed_bands.all(axis=1)
        assert complete.sum() > 70000
        np.testing.assert_allclose(
            nicer_catalog.extinction[complete],
            base["extinction"][complete],
            atol=1e-10,
        )
        np.testing.assert_allclose(
            nicer_catalog.variance[complete],
            base["variance"][complete],
            atol=1e-10,
        )

    def test_partial_sources_consistent(self, nicer_catalog, baseline_dir):
        """Sources with missing bands: the projection used here is the exact
        sigma->infinity limit of the legacy sigma=100 substitution, so values
        agree closely; large deviations only occur for junk catalog errors
        (~10 mag), where the legacy estimates were meaningless anyway."""
        base = np.load(baseline_dir / "nicer_science.npz")
        both = np.isfinite(nicer_catalog.extinction) & np.isfinite(base["extinction"])
        diff = np.abs(nicer_catalog.extinction[both] - base["extinction"][both])
        assert np.median(diff) < 1e-5
        assert np.percentile(diff, 99) < 0.01

    def test_control_field_self(self, control, legacy_control, baseline_dir):
        cat = control.nicer(legacy_control)
        base = np.load(baseline_dir / "nicer_control_self.npz")
        both = np.isfinite(cat.extinction) & np.isfinite(base["extinction"])
        diff = np.abs(cat.extinction[both] - base["extinction"][both])
        assert np.median(diff) < 1e-3
        # Scientific invariant: extinction-free field peaks at ~0
        assert abs(np.nanmedian(cat.extinction)) < 0.05


class TestControlMeasurements:
    """Only valid measurements enter the statistics of the control field."""

    INVALID = (np.nan, 0.0, -0.1, np.inf, 1e9)

    @staticmethod
    def _statistics(control):
        from pnicer.nicer import control_field_statistics

        return control_field_statistics(control)

    @staticmethod
    def _copy(phot, mags):
        bands = phot.band_names
        return Photometry(
            dict(zip(bands, mags.T, strict=True)),
            dict(zip(bands, phot.magnitude_errors.T, strict=True)),
            dict(zip(bands, phot.extinction_vector, strict=True)),
        )

    def test_demo_control_field(self, control):
        """Same as with the invalid measurements removed beforehand."""
        valid = control.observed_bands
        assert (np.isfinite(control.magnitudes) & ~valid).sum() > 6000
        mags = np.where(valid, control.magnitudes, np.nan)
        for a, b in zip(
            self._statistics(control),
            self._statistics(self._copy(control, mags)),
            strict=True,
        ):
            np.testing.assert_array_equal(a, b)

    @pytest.mark.parametrize("error", INVALID)
    def test_photometry(self, rng, error):
        n = 500
        mags = rng.normal([14.8, 14.2, 14.0], 0.1, (n, 3))
        errs = np.full((n, 3), 0.05)
        bands, law = ("J", "H", "Ks"), {"J": 2.5, "H": 1.55, "Ks": 1.0}

        def statistics(mags):
            return self._statistics(
                Photometry(
                    dict(zip(bands, mags.T, strict=True)),
                    dict(zip(bands, errs.T, strict=True)),
                    law,
                )
            )

        errs[:50, 0] = errs[30:90, 2] = error
        limits, missing = mags.copy(), mags.copy()
        limits[:50, 0], limits[30:90, 2] = 25.0, 99.0
        missing[:50, 0] = missing[30:90, 2] = np.nan
        for a, b in zip(statistics(limits), statistics(missing), strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(statistics(limits)[0], [0.6, 0.2], atol=0.03)

    @pytest.mark.parametrize("error", INVALID)
    def test_colors(self, rng, error):
        """Each color has its own error."""
        a, b = rng.normal(0.6, 0.1, 300), rng.normal(0.2, 0.05, 300)
        errs = np.full(300, 0.05)
        errs[:40] = error
        control = Colors(
            {"a": np.where(errs == 0.05, a, 30.0), "b": b},
            {"a": errs, "b": np.full(300, 0.05)},
            {"a": 1.0, "b": 1.0},
        )
        color0, cov = self._statistics(control)
        np.testing.assert_allclose(color0, [a[40:].mean(), b.mean()])
        np.testing.assert_allclose(cov[0, 0], np.var(a[40:], ddof=1))
        np.testing.assert_allclose(cov[1, 1], np.var(b, ddof=1))

    @pytest.mark.parametrize("error", [1e9, np.ma.masked])
    def test_sentinel_magnitude(self, error):
        """Gave a mean of 33 mag, and an extinction of -32 mag."""
        errs = np.ma.array([0.1, 0.1, 0.1])
        errs[2] = error
        law = {"J": 2.0, "H": 1.0}
        control = Photometry(
            {"J": [12.0, 12.0, 111.0], "H": [12.0, 12.0, 12.0]},
            {"J": errs, "H": [0.1, 0.1, 0.1]},
            law,
        )
        color0, cov = self._statistics(control)
        assert color0[0] == 0.0 and cov[0, 0] == 0.0
        science = Photometry({"J": [13.0], "H": [12.0]}, {"J": [0.1], "H": [0.1]}, law)
        np.testing.assert_allclose(science.nicer(control).extinction, 1.0)

    def test_no_valid_errors(self):
        control = _colors(("J-H", "H-Ks"), ([0.5, 0.6], [0.1, 0.2]), errors=np.nan)
        with pytest.raises(ValueError, match="valid errors"):
            control.nicer(control)


class TestNicerBehavior:
    def test_color0_matches_control(self, orion, control):
        from pnicer.nicer import control_field_statistics

        color0, cov = control_field_statistics(control)
        via_control = orion.nicer(control)
        via_color0 = orion.nicer(color0=color0, color0_cov=cov)
        np.testing.assert_allclose(
            via_control.extinction, via_color0.extinction, atol=1e-12
        )

    def test_min_dim(self, orion, control):
        strict = orion.nicer(control, min_dim=2)
        loose = orion.nicer(control, min_dim=1)
        complete = orion.observed_bands.all(axis=1)
        assert np.isnan(strict.extinction[~complete]).all()
        n_strict = np.isfinite(strict.extinction).sum()
        n_loose = np.isfinite(loose.extinction).sum()
        assert n_strict < n_loose

    def test_requires_control_or_color0(self, orion):
        with pytest.raises(ValueError, match="control field or intrinsic"):
            orion.nicer()

    def test_single_color_closed_form(self):
        """1-color NICER: A = (c - c0)/k, Var = (V + sigma^2)/k^2."""
        col = Colors(
            colors={"J-H": np.array([1.5, 0.7])},
            errors={"J-H": np.array([0.1, 0.2])},
            reddening={"J-H": 0.95},
        )
        cat = col.nicer(color0=np.array([0.5]), color0_cov=np.array([0.2**2]))
        np.testing.assert_allclose(cat.extinction, [1.0 / 0.95, 0.2 / 0.95])
        np.testing.assert_allclose(
            cat.variance,
            [(0.2**2 + 0.1**2) / 0.95**2, (0.2**2 + 0.2**2) / 0.95**2],
        )

    def test_nicer_equals_k1_posterior_multidim(self, orion, control):
        """Mathematical correctness anchor: NICER must be identical to the
        K=1 case of the Bayesian posterior machinery (which is itself
        verified against brute-force numerical integration), for all
        missingness patterns of the real Orion data."""
        from pnicer import IntrinsicColorModel
        from pnicer.nicer import control_field_statistics

        nicer = orion.nicer(control)
        color0, cov = control_field_statistics(control)
        model = IntrinsicColorModel(
            weights=np.array([1.0]),
            means=color0[None, :],
            covariances=cov[None, :, :],
            color_names=orion.color_names,
            reddening_vector=orion.reddening_vector,
        )
        post = model.posterior(orion)
        both = np.isfinite(nicer.extinction) & np.isfinite(post.mean())
        assert both.sum() > 80000
        np.testing.assert_allclose(
            nicer.extinction[both], post.mean()[both], atol=1e-12
        )
        np.testing.assert_allclose(
            nicer.variance[both], post.variance()[both], atol=1e-12
        )

    def test_color0_cov_diagonal_equals_matrix(self):
        """1-d (diagonal variances) and 2-d covariance input must agree."""
        col = Colors(
            colors={"a": np.array([1.0]), "b": np.array([0.5])},
            errors={"a": np.array([0.1]), "b": np.array([0.1])},
            reddening={"a": 0.95, "b": 0.55},
        )
        c0 = np.array([0.4, 0.2])
        diag = col.nicer(color0=c0, color0_cov=np.array([0.04, 0.02]))
        full = col.nicer(color0=c0, color0_cov=np.diag([0.04, 0.02]))
        np.testing.assert_allclose(diag.extinction, full.extinction)
        np.testing.assert_allclose(diag.variance, full.variance)

    @pytest.mark.parametrize("shape", [(), (1,), (1, 1), (3,), (2, 1), (2, 2, 1)])
    def test_color0_cov_shape(self, shape):
        col = _colors(("J-H", "H-Ks"), ([1.0], [0.5]))
        with pytest.raises(ValueError, match="color0_cov must have shape"):
            col.nicer(color0=np.array([0.4, 0.2]), color0_cov=np.full(shape, 0.01))

    @pytest.mark.parametrize(
        "cov, match",
        [
            ([-0.005, 0.0], "negative"),
            ([[0.1, 0.0], [0.0, -0.1]], "negative"),
            ([np.nan, -0.1], "negative"),
            ([[0.0, 99.0], [0.0, 0.0]], "symmetric"),
            ([[0.1, 0.05], [0.04, 0.1]], "symmetric"),
        ],
    )
    def test_invalid_color0_cov(self, cov, match):
        """These gave estimates with a wrong or meaningless variance."""
        col = _colors(("J-H", "H-Ks"), ([1.0], [0.5]))
        with pytest.raises(ValueError, match=match):
            col.nicer(color0=np.array([0.4, 0.2]), color0_cov=cov)

    def test_roundoff_asymmetry_accepted(self):
        col = _colors(("J-H", "H-Ks"), ([1.0], [0.5]))
        cov = np.array([[0.01, 0.003], [0.003 * (1 + 1e-13), 0.02]])
        cat = col.nicer(color0=np.array([0.4, 0.2]), color0_cov=cov)
        assert np.isfinite(cat.extinction[0])

    def test_unknown_statistics(self):
        """NaN only affects the sources that need the value; it raised an
        error for the sources that do not."""
        nan = np.nan
        col = _colors(("J-H", "H-Ks"), ([1.0, nan, 1.0], [nan, 0.5, 0.5]))
        known = col.nicer(color0=[0.4, 0.2], color0_cov=[0.01, 0.02]).extinction
        joint = [[0.01, nan], [nan, 0.02]]
        for color0, cov, expected in (
            ([0.4, 0.2], [0.01, nan], [True, False, False]),
            ([0.4, 0.2], np.ma.array([0.01, 9.0], mask=[0, 1]), [True, False, False]),
            ([nan, 0.2], [0.01, 0.02], [False, True, False]),
            ([0.4, 0.2], joint, [True, True, False]),
        ):
            cat = col.nicer(color0=color0, color0_cov=cov)
            np.testing.assert_array_equal(
                cat.extinction, np.where(expected, known, np.nan)
            )
            np.testing.assert_array_equal(np.isfinite(cat.variance), expected)


def _colors(names, values, errors=0.05):
    values = [np.asarray(v, dtype=float) for v in values]
    reddening = {"J-H": 0.95, "H-Ks": 0.55}
    return Colors(
        colors=dict(zip(names, values, strict=True)),
        errors={n: np.full(values[0].size, errors) for n in names},
        reddening={n: reddening.get(n, 1.0) for n in names},
    )


class TestControlBasis:
    def test_swapped_colors_rejected(self, rng):
        """The control statistics are matched by position: swapped axes gave
        a wrong extinction without any message."""
        jh, hk = rng.normal(0.6, 0.1, 500), rng.normal(0.2, 0.05, 500)
        science = _colors(("J-H", "H-Ks"), (jh, hk))
        swapped = _colors(("H-Ks", "J-H"), (hk, jh))
        with pytest.raises(ValueError, match="color order"):
            science.nicer(swapped)

    @pytest.mark.parametrize("names", [("Ks", "H", "J"), ("H", "J", "Ks")])
    def test_other_band_order_rejected(self, rng, names):
        """A - B is not B - A, but only the names of the colors differ."""
        law = {"J": 2.5, "H": 1.55, "Ks": 1.0}
        ks = rng.normal(14, 1, 300)
        mags = {"J": ks + 0.6, "H": ks + 0.2, "Ks": ks}
        errs = dict.fromkeys(mags, np.full(300, 0.05))
        science = Photometry(mags, errs, law)
        control = Photometry({b: mags[b] for b in names}, errs, law)
        with pytest.raises(ValueError, match="band order"):
            science.nicer(control)
        model = control.fit_intrinsic_colors(n_components=1, completeness=None)
        with pytest.raises(ValueError, match="band order"):
            science.pnicer(model)
        with pytest.raises(ValueError, match="band order"):
            model.posterior_grid(science, np.linspace(0, 1, 3))
        # Other bands may be the same under another name
        renamed = {"J": "J2", "H": "H2", "Ks": "K2"}
        control = Photometry(
            *({renamed[b]: x[b] for b in mags} for x in (mags, errs, law))
        )
        with pytest.warns(UserWarning, match="differ from control"):
            science.nicer(control)
        model = control.fit_intrinsic_colors(n_components=1, completeness=None)
        with pytest.warns(UserWarning, match="differ from model"):
            science.pnicer(model)

    @pytest.mark.parametrize("names", [("K", "H", "J"), ("H", "J", "K")])
    def test_shared_bands_at_other_positions_rejected(self, rng, names):
        """One band under another name must not disable the check."""
        law = {"J": 2.5, "H": 1.55, "K": 1.0, "Ks": 1.0}
        k = rng.normal(14, 1, 300)
        mags = {"J": k + 0.6, "H": k + 0.2, "K": k, "Ks": k}
        errs = dict.fromkeys(mags, np.full(300, 0.05))
        control = Photometry({b: mags[b] for b in ("J", "H", "Ks")}, errs, law)
        model = control.fit_intrinsic_colors(n_components=1, completeness=None)
        science = Photometry({b: mags[b] for b in names}, errs, law)
        with pytest.raises(ValueError, match="band order"):
            science.nicer(control)
        with pytest.raises(ValueError, match="band order"):
            science.pnicer(model)
        # In the same order, the band with another name only causes a warning
        science = Photometry({b: mags[b] for b in ("J", "H", "K")}, errs, law)
        with pytest.warns(UserWarning, match="differ from control"):
            science.nicer(control)
        with pytest.warns(UserWarning, match="differ from model"):
            science.pnicer(model)

    def test_different_names_warn(self, rng):
        jh, hk = rng.normal(0.6, 0.1, 500), rng.normal(0.2, 0.05, 500)
        science = _colors(("J-H", "H-Ks"), (jh, hk))
        control = _colors(("Y-J", "H-Ks"), (jh, hk))
        with pytest.warns(UserWarning, match="differ from control"):
            science.nicer(control)


class TestSparseControl:
    """Control fields whose colors come from different sources."""

    def test_statistics_definition(self):
        """Marginal means, products over the common sources, also with
        infinite values."""
        from pnicer.nicer import control_field_statistics

        a = np.array([0.0, 2.0, 10.0, np.nan, np.inf])
        b = np.array([0.0, 2.0, np.nan, 10.0, 3.0])
        color0, cov = control_field_statistics(_colors(("a", "b"), (a, b)))
        mean_a, mean_b = np.mean([0, 2, 10]), np.mean([0, 2, 10, 3])
        np.testing.assert_allclose(color0, [mean_a, mean_b])
        cross = (0 - mean_a) * (0 - mean_b) + (2 - mean_a) * (2 - mean_b)
        expected = [
            [np.var([0, 2, 10], ddof=1), cross / (2 - 1)],
            [cross / (2 - 1), np.var([0, 2, 10, 3], ddof=1)],
        ]
        np.testing.assert_allclose(cov, expected)

    @pytest.mark.parametrize("control_method", ["sample", "deconvolved"])
    def test_unmeasured_color(self, rng, control_method):
        """A control field without Ks still calibrates J - H."""
        n = 400
        mags = {"J": rng.normal(15.0, 0.1, n), "H": rng.normal(14.4, 0.1, n)}
        mags["Ks"] = np.full(n, np.nan)
        errs = {b: np.full(n, 0.05) for b in mags}
        law = {"J": 2.5, "H": 1.55, "Ks": 1.0}
        control = Photometry(mags, errs, law)
        estimate = control.nicer(control, control_method=control_method)
        assert abs(estimate.extinction.mean()) < 1e-8
        # Sources that need the unmeasured color get no estimate
        full = Photometry({**mags, "Ks": np.full(n, 14.2)}, errs, law)
        if control_method == "sample":
            mixed = full.nicer(control)
        else:
            with pytest.warns(RuntimeWarning, match=r"\(J, H, Ks\): 400"):
                mixed = full.nicer(control, control_method=control_method)
        assert np.isnan(mixed.extinction).all() and np.isnan(mixed.variance).all()

    def test_indefinite_covariance(self, rng):
        """Three colors measured in pairs by disjoint sources: the pairwise
        covariance has a negative eigenvalue."""
        n = 1000
        base = rng.normal(0, 1, (3, n))
        nan = np.full(n, np.nan)
        a = np.concatenate([base[0], base[1], nan])
        b = np.concatenate([base[0], nan, base[2]])
        c = np.concatenate([nan, base[1], -base[2]])
        control = _colors(("a", "b", "c"), (a, b, c))
        raw = np.ma.cov(np.ma.masked_invalid(control.raw_colors.T))
        assert np.linalg.eigvalsh(np.asarray(raw))[0] < -0.5
        science = _colors(("a", "b", "c"), rng.normal(0, 1, (3, 50)))
        with pytest.warns(RuntimeWarning, match="not positive definite"):
            cat = science.nicer(control)
        assert np.all(cat.variance > 0)
        assert np.isfinite(cat.extinction).all()

    def test_no_reddening(self):
        """A color without reddening gives no estimate, not an infinite one."""
        col = Colors({"a": np.array([1.0])}, {"a": np.array([0.1])}, {"a": 0.0})
        cat = col.nicer(color0=np.array([0.5]))
        assert np.isnan(cat.extinction[0]) and np.isnan(cat.variance[0])


class TestDeconvolvedControl:
    MEAN = np.array([0.6, 0.2])
    COV = np.array([[0.010, 0.002], [0.002, 0.004]])

    def _photometry(self, rng, n, missing=0.0, invalid=0):
        colors = rng.multivariate_normal(self.MEAN, self.COV, n)
        ks = rng.uniform(12, 14, n)
        mags = np.column_stack([ks + colors.sum(axis=1), ks + colors[:, 1], ks])
        errs = rng.uniform(0.02, 0.15, (n, 3))
        mags += rng.normal(0, errs)
        mags[rng.random((n, 3)) < missing] = np.nan
        mags[:invalid, 0] = 25.0  # limits, flagged by the error
        errs[:invalid, 0] = np.nan
        bands = ("J", "H", "Ks")
        return Photometry(
            dict(zip(bands, mags.T, strict=True)),
            dict(zip(bands, errs.T, strict=True)),
            {"J": 2.5, "H": 1.55, "Ks": 1.0},
        )

    def test_recovers_intrinsic_distribution(self, rng):
        """The errors are removed, limits ignored, partial sources used."""
        from pnicer.nicer import (
            control_field_statistics,
            deconvolved_control_statistics,
        )

        control = self._photometry(rng, 20000, missing=0.2, invalid=300)
        mean, cov = deconvolved_control_statistics(control)
        np.testing.assert_allclose(mean, self.MEAN, atol=0.005)
        np.testing.assert_allclose(cov, self.COV, atol=0.0007)
        mean, cov = control_field_statistics(control)
        np.testing.assert_allclose(mean, self.MEAN, atol=0.005)
        assert cov[0, 0] > 2 * self.COV[0, 0]  # contains the errors

    @pytest.mark.parametrize(
        "patterns",
        [
            [(1, 1, 1)],
            [(1, 1, 0)],
            [(1, 1, 0), (0, 1, 1)],
            [(1, 1, 0), (0, 1, 1), (1, 0, 1)],
            [(1, 0, 1)],
        ],
    )
    def test_statistics_can_be_reused(self, rng, patterns):
        """Unconstrained values were finite numbers, and gave plausible
        extinctions for sources without a calibration."""
        from pnicer.nicer import deconvolved_control_statistics

        control = self._photometry(rng, 600)
        mags = control.magnitudes
        mags[~np.tile(np.array(patterns, bool), (600 // len(patterns), 1))] = np.nan
        bands, law = control.band_names, {"J": 2.5, "H": 1.55, "Ks": 1.0}
        control = Photometry(
            dict(zip(bands, mags.T, strict=True)),
            dict(zip(bands, control.magnitude_errors.T, strict=True)),
            law,
        )
        color0, cov = deconvolved_control_statistics(control)
        measured = [any(p[i] and p[i + 1] for p in patterns) for i in range(2)]
        np.testing.assert_array_equal(np.isfinite(color0), measured)
        np.testing.assert_array_equal(np.isfinite(np.diag(cov)), measured)
        assert (
            np.isfinite(cov[0, 1])
            == np.isfinite(cov[1, 0])
            == (patterns == [(1, 1, 1)])
        )

        star = np.array([[16.3, 14.75, 14.0]] * 4)
        star[1, 2] = star[2, 0] = star[3, 1] = np.nan
        science = Photometry(
            dict(zip(bands, star.T, strict=True)),
            dict.fromkeys(bands, np.full(4, 0.03)),
            law,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            direct = science.nicer(control, control_method="deconvolved")
        reused = science.nicer(color0=color0, color0_cov=cov)
        expected = direct.extinction
        if patterns == [(1, 0, 1)]:  # J - Ks does not follow from its parts
            assert np.isfinite(expected).tolist() == [False, False, False, True]
            expected = np.full(4, np.nan)
        elif len(patterns) == 3:
            assert np.isfinite(expected).tolist() == [False, True, True, True]
            expected[3] = np.nan
        np.testing.assert_array_equal(reused.extinction, expected)

    def test_variance_is_calibrated(self, rng):
        """With the noise removed, the variance matches the actual scatter."""
        control = self._photometry(rng, 20000)
        science = self._photometry(rng, 20000)
        pulls = {}
        for method in ("sample", "deconvolved"):
            cat = science.nicer(control, control_method=method)
            pulls[method] = np.std(cat.extinction / cat.error)
        assert np.isclose(pulls["deconvolved"], 1.0, atol=0.02)
        assert pulls["sample"] < 0.85

    def test_invalid_method(self, rng):
        phot = self._photometry(rng, 100)
        with pytest.raises(ValueError, match="control_method"):
            phot.nicer(phot, control_method="xd")
