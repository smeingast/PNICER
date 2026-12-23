"""Tests of the adaptive control-field iterations (Lombardi 2018, Sect. 2.6).

The synthetic setup mirrors the paper's validation: a two-population field
(bright "stars", faint steep-counts "galaxies") observed through per-band
completeness functions. Extinction shifts the population mix; the adaptive
iterations must correct the resulting bias.
"""

import numpy as np
import pytest
from scipy.special import erfc

from pnicer import Photometry
from pnicer.completeness import CompletenessModel

BAND_NAMES = ("J", "H", "Ks")
BAND_EXT = np.array([2.5, 1.55, 1.0])
EXTINCTION = dict(zip(BAND_NAMES, BAND_EXT, strict=True))
M50 = np.array([17.5, 16.9, 16.3])
WIDTH = np.array([0.35, 0.35, 0.35])


def _completeness(mags, band, m50=M50):
    return 0.5 * erfc((mags - m50[band]) / (np.sqrt(2) * WIDTH[band]))


def _draw_population(rng, n, extinction=0.0, m50=M50):
    """Two intrinsic populations, observed through the completeness."""
    n_star = int(0.65 * n)
    n_gal = n - n_star
    # Stars: blue colors, shallow counts; galaxies: red colors, steep counts
    col_star = rng.multivariate_normal(
        [0.45, 0.15], np.diag([0.015, 0.008]), size=n_star
    )
    col_gal = rng.multivariate_normal([1.1, 0.75], np.diag([0.04, 0.03]), size=n_gal)
    ks_star = 16.5 - rng.exponential(1.0 / (0.30 * np.log(10)), size=n_star)
    ks_gal = 17.0 - rng.exponential(1.0 / (0.55 * np.log(10)), size=n_gal)
    colors = np.vstack([col_star, col_gal])
    ks = np.concatenate([ks_star, ks_gal])
    labels = np.concatenate([np.zeros(n_star, bool), np.ones(n_gal, bool)])

    h = ks + colors[:, 1]
    j = h + colors[:, 0]
    mags = np.column_stack([j, h, ks]) + extinction * BAND_EXT[None, :]

    errs = np.clip(
        0.02 + 0.04 * 10 ** (0.35 * (mags - (m50[None, :] - 1.0))), 0.02, 0.25
    )
    noisy = mags + rng.standard_normal(mags.shape) * errs

    # Band detection through the completeness functions
    for b in range(3):
        detected = rng.random(len(ks)) < _completeness(mags[:, b], b, m50)
        noisy[~detected, b] = np.nan
    usable = np.isfinite(noisy).sum(axis=1) >= 2
    noisy, errs, labels = noisy[usable], errs[usable], labels[usable]

    phot = Photometry(
        magnitudes=dict(zip(BAND_NAMES, noisy.T, strict=True)),
        errors=dict(zip(BAND_NAMES, errs.T, strict=True)),
        extinction=EXTINCTION,
    )
    return phot, labels


@pytest.fixture(scope="module")
def fitted_population_model():
    rng = np.random.default_rng(7)
    control, _ = _draw_population(rng, 30000)
    completeness = CompletenessModel.from_parameters(BAND_NAMES, M50, WIDTH)
    return control.fit_intrinsic_colors(
        n_components=3, random_state=0, completeness=completeness
    )


@pytest.fixture
def population_model(fitted_population_model):
    """Shared fitted model plus a fresh generator per test (order-independent)."""
    return fitted_population_model, np.random.default_rng(8)


class TestWeightsAtExtinction:
    def test_zero_extinction_recovers_fit_weights(self, population_model):
        """Sources below the completeness floor deviate marginally."""
        model, _ = population_model
        w0 = model.weights_at_extinction(np.array([0.0]))[0]
        np.testing.assert_allclose(w0, model.weights, atol=1e-3)

    def test_faint_red_component_dies_first(self, population_model):
        """The galaxy-like (red, faint) component loses weight fastest."""
        model, _ = population_model
        gal = int(np.argmin(np.sum((model.means - [1.1, 0.75]) ** 2, axis=1)))
        w = model.weights_at_extinction(np.array([0.0, 1.0, 2.0]))
        rel = w[:, gal] / w[0, gal]
        assert rel[1] < 0.8
        assert rel[2] < rel[1]


class TestPatternConditioning:
    """Population weights conditioned on the science detection pattern."""

    def test_band_subset_matches_manual(self, population_model):
        model, _ = population_model
        a = np.array([0.0, 1.0, 2.0])
        bands = np.array([False, True, True])
        obs = model.control_observed
        used = np.isfinite(model.responsibilities).all(axis=1) & obs[:, 1:].all(axis=1)
        survival = model.completeness.survival(
            model.control_magnitudes[used],
            obs[used] & bands[None, :],
            model.band_extinction,
            a,
        )
        manual = survival.T @ model.responsibilities[used]
        manual /= manual.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(
            model.weights_at_extinction(a, bands=bands), manual, rtol=1e-12
        )
        np.testing.assert_allclose(
            model.weights_at_extinction(a, bands=[1, 2]), manual, rtol=1e-12
        )

    @pytest.mark.parametrize(
        "bands, match",
        [
            ([], "At least one band"),
            (np.zeros(3, dtype=bool), "At least one band"),
            ([5], "must lie in"),
            ([0.5], "must be integers"),
            (np.ones(2, dtype=bool), "must have 3 entries"),
        ],
    )
    def test_invalid_bands_rejected(self, population_model, bands, match):
        model, _ = population_model
        with pytest.raises(ValueError, match=match):
            model.weights_at_extinction(np.array([0.0]), bands=bands)

    def test_uncovered_pattern_falls_back(self, population_model):
        """A pattern no control source covers uses the shared table."""
        import copy

        from pnicer.model import PatternCoverageError

        model, _ = population_model
        sparse = copy.copy(model)
        sparse.control_observed = model.control_observed.copy()
        sparse.control_observed[:, 0] = False  # no control source has J
        a = np.array([0.0, 1.0])
        with pytest.raises(PatternCoverageError):
            sparse.weights_at_extinction(a, bands=[0, 1])
        with pytest.warns(RuntimeWarning, match="unconditioned"):
            fallback = sparse._pattern_weights(a, 0.01, np.array([True, True, False]))
        np.testing.assert_allclose(fallback, sparse.weights_at_extinction(a))

    def test_unconditioned_matches_global_table(self, population_model):
        """pattern_conditioned=False reproduces the single shared table."""
        from pnicer.posterior import component_terms, exact_adaptive_posterior

        model, rng = population_model
        science, _ = _draw_population(rng, 3000, extinction=1.0)
        a_table = np.arange(-2.0, 8.0 + 1e-9, 0.02)
        reference = exact_adaptive_posterior(
            component_terms(science, model.means, model.covariances),
            weight_table=model.weights_at_extinction(a_table),
            a_table=a_table,
            coordinates=None,
            extinction_vector=None,
        )
        post = model.posterior(science, adaptive=True, pattern_conditioned=False)
        np.testing.assert_allclose(post.mean(), reference.mean(), rtol=1e-12)

    @pytest.mark.parametrize("a_true", [1.5, 2.0])
    def test_reduces_bias_of_incomplete_patterns(self, population_model, a_true):
        """Sources detected in H and Ks only: the conditioned population
        (survival in H and Ks) removes most of the shared table's bias."""
        model, rng = population_model
        science, _ = _draw_population(rng, 40000, extinction=a_true)
        hk = (science.observed_bands == [False, True, True]).all(axis=1)
        assert hk.sum() > 1000

        def bias(**kwargs):
            cat = model.posterior(science, adaptive=True, **kwargs).discretize()
            return _weighted_bias(
                type(cat)(cat.extinction[hk], cat.variance[hk]), a_true
            )

        conditioned, shared = bias(), bias(pattern_conditioned=False)
        assert abs(conditioned) < abs(shared)
        assert abs(conditioned) < 0.05


def _weighted_bias(cat, a_true):
    good = np.isfinite(cat.extinction) & (cat.variance > 0)
    w = 1.0 / cat.variance[good]
    return np.sum((cat.extinction[good] - a_true) * w) / np.sum(w)


class TestBiasCorrection:
    """Constant-extinction injection with ground truth (L18 Eq. 37 metric)."""

    @pytest.mark.parametrize("a_true", [1.0, 2.0])
    def test_adaptive_removes_population_bias(self, population_model, a_true):
        model, rng = population_model
        science, _ = _draw_population(rng, 30000, extinction=a_true)
        plain = _weighted_bias(model.posterior(science).discretize(), a_true)
        exact = _weighted_bias(
            model.posterior(science, adaptive=True).discretize(), a_true
        )
        assert abs(exact) < abs(plain)
        assert abs(exact) < 0.05

    def test_zero_extinction_unbiased(self, population_model):
        model, rng = population_model
        science, _ = _draw_population(rng, 20000, extinction=0.0)
        for adaptive in (False, True):
            cat = model.posterior(science, adaptive=adaptive).discretize()
            assert abs(_weighted_bias(cat, 0.0)) < 0.05

    @pytest.mark.parametrize("a_true", [1.0, 2.0])
    def test_iterative_scheme_reduces_bias_too(self, population_model, a_true):
        """The published Lombardi (2018) scheme also corrects at high A;
        its known weakness (positive bias for broad posteriors at A ~ 0)
        is why "exact" is the default."""
        model, rng = population_model
        science, _ = _draw_population(rng, 20000, extinction=a_true)
        plain = _weighted_bias(model.posterior(science).discretize(), a_true)
        iterative = _weighted_bias(
            model.posterior(
                science, adaptive=True, adaptive_method="iterative"
            ).discretize(),
            a_true,
        )
        assert abs(iterative) < abs(plain)


class TestGridValidation:
    @pytest.mark.parametrize(
        "a_grid",
        [
            np.linspace(3, -1, 41),
            [0.0, 1.0, 1.0, 2.0],
            [0.0, np.nan, 1.0],
            [0.0, np.inf],
            [[0.0, 1.0]],
            [],
        ],
    )
    def test_invalid_grids_rejected(self, population_model, a_grid):
        """Interpolation on a descending grid gives wrong population weights
        without any message."""
        model, rng = population_model
        science, _ = _draw_population(rng, 50)
        for method in ("exact", "iterative"):
            with pytest.raises(ValueError, match="strictly increasing"):
                model.posterior(
                    science, adaptive=True, adaptive_method=method, a_grid=a_grid
                )
        with pytest.raises(ValueError, match="strictly increasing"):
            model.posterior_grid(science, a_grid, adaptive=True)

    def test_iterative_requires_uniform_grid(self, population_model):
        """The averages do not contain the cell widths: a finer part of the
        grid attracted the estimates."""
        model, rng = population_model
        science, _ = _draw_population(rng, 50)
        a_grid = np.append(np.arange(-1.0, 0.0, 0.01), np.arange(0.0, 5.0, 0.1))
        options = {"adaptive": True, "adaptive_method": "iterative"}
        with pytest.raises(ValueError, match="uniformly spaced"):
            model.posterior(science, a_grid=a_grid, **options)
        exact = model.posterior(science, adaptive=True, a_grid=a_grid)
        assert np.isfinite(exact.mean()).any()
        default = model.posterior(science, **options)
        for grid in (np.arange(-1.0, 5.25, 0.25), np.linspace(-1, 5, 25, dtype="f4")):
            np.testing.assert_allclose(
                model.posterior(science, a_grid=grid, **options).mean(), default.mean()
            )

    def test_plain_grid_may_descend(self, population_model):
        model, rng = population_model
        science, _ = _draw_population(rng, 50)
        a_grid = np.linspace(-1, 3, 41)
        np.testing.assert_allclose(
            model.posterior_grid(science, a_grid[::-1])[:, ::-1],
            model.posterior_grid(science, a_grid),
        )


class TestExactVsGrid:
    def test_exact_agrees_with_grid_reference(self, population_model):
        """The quadrature-based exact posterior vs the independent grid
        evaluation with extinction-dependent weights in the likelihood."""
        model, rng = population_model
        science, _ = _draw_population(rng, 4000, extinction=1.0)
        a_grid = np.arange(-2.0, 8.0, 0.05)

        post = model.posterior(science, adaptive=True)
        pdf_grid = model.posterior_grid(science, a_grid, adaptive=True)

        mean_exact = post.mean()
        norm = pdf_grid.sum(axis=1)
        mean_grid = (pdf_grid @ a_grid) / np.where(norm > 0, norm, np.nan)
        good = np.isfinite(mean_exact) & np.isfinite(mean_grid)
        # Extinction at A=1 removes most faint synthetic sources
        assert good.sum() > 800
        diff = np.abs(mean_exact[good] - mean_grid[good])
        assert np.median(diff) < 0.01
        assert np.percentile(diff, 95) < 0.05


class TestDifferentDepths:
    """A science field one magnitude shallower than the control field."""

    SHALLOW = M50 - 1.0

    @pytest.mark.parametrize("a_true", [0.0, 0.25, 1.0])
    def test_science_completeness_reduces_bias(self, population_model, a_true):
        model, rng = population_model
        science, _ = _draw_population(rng, 150000, a_true, m50=self.SHALLOW)
        shallow = CompletenessModel.from_parameters(BAND_NAMES, self.SHALLOW, WIDTH)
        complete = science.observed_bands.all(axis=1)

        def bias(**kwargs):
            cat = model.posterior(science, adaptive=True, **kwargs).discretize()
            return _weighted_bias(
                type(cat)(cat.extinction[complete], cat.variance[complete]), a_true
            )

        separate, single = bias(science_completeness=shallow), bias()
        assert abs(separate) < abs(single)
        assert abs(separate) < 0.02

    def test_equal_depth_reproduces_default(self, population_model):
        model, rng = population_model
        science, _ = _draw_population(rng, 5000, extinction=1.0)
        default = model.posterior(science, adaptive=True)
        same = model.posterior(
            science, adaptive=True, science_completeness=model.completeness
        )
        np.testing.assert_array_equal(same.mean(), default.mean())
        np.testing.assert_array_equal(same.variance(), default.variance())
        with pytest.raises(ValueError, match="requires adaptive"):
            model.posterior(science, science_completeness=model.completeness)
        with pytest.raises(ValueError, match="requires adaptive"):
            model.posterior_grid(
                science, np.zeros(1), science_completeness=model.completeness
            )


class TestCompletenessInput:
    def test_invalid_input_rejected(self, population_model):
        """A misspelled option disabled the correction, and bands in another
        order got the limits of each other."""
        model, rng = population_model
        phot, _ = _draw_population(rng, 1000)
        for completeness in ("typo", "Fit", True):
            with pytest.raises(ValueError, match="completeness must be"):
                phot.pnicer(phot, completeness=completeness)
        for names in (("Ks", "H", "J"), ("J", "H", "K")):
            other = CompletenessModel.from_parameters(names, M50, WIDTH)
            with pytest.raises(ValueError, match="do not match the control"):
                phot.fit_intrinsic_colors(completeness=other)
            with pytest.raises(ValueError, match="do not match"):
                model.posterior(phot, adaptive=True, science_completeness=other)
        for evaluate in (
            lambda **kw: model.posterior(phot, **kw),
            lambda **kw: model.posterior_grid(phot, np.zeros(1), **kw),
        ):
            with pytest.raises(ValueError, match="must be a CompletenessModel"):
                evaluate(adaptive=True, science_completeness="fit")

    def test_science_bands(self, population_model):
        """The completeness is that of the science bands, which is checked even
        without usable sources."""
        model, rng = population_model
        phot, _ = _draw_population(rng, 1000)
        shallow = CompletenessModel.from_parameters(BAND_NAMES, M50 - 1, WIDTH)
        empty = Photometry(
            {b: [np.nan] for b in BAND_NAMES},
            {b: [0.05] for b in BAND_NAMES},
            EXTINCTION,
        )
        one_band = CompletenessModel.from_parameters(("J",), M50[:1], WIDTH[:1])
        for science in (phot, empty):
            with pytest.raises(ValueError, match="do not match the science"):
                model.posterior(science, adaptive=True, science_completeness=one_band)
            with pytest.raises(ValueError, match="do not match the science"):
                model.posterior_grid(
                    science,
                    np.arange(3.0),
                    adaptive=True,
                    science_completeness=one_band,
                )
        # With another name for one band, its completeness has that name too
        names = ("J", "H", "K")
        renamed = Photometry(
            dict(zip(names, phot.magnitudes.T, strict=True)),
            dict(zip(names, phot.magnitude_errors.T, strict=True)),
            dict(zip(names, EXTINCTION.values(), strict=True)),
        )
        other = CompletenessModel.from_parameters(names, M50 - 1, WIDTH)
        with pytest.warns(UserWarning, match="differ from model"):
            estimate = model.posterior(
                renamed, adaptive=True, science_completeness=other
            )
        np.testing.assert_array_equal(
            estimate.mean(),
            model.posterior(phot, adaptive=True, science_completeness=shallow).mean(),
        )

    def test_color_input(self, rng):
        from pnicer import Colors

        colors = Colors(
            {"J-H": rng.normal(0.6, 0.1, 200)},
            {"J-H": np.full(200, 0.05)},
            {"J-H": 0.95},
        )
        other = CompletenessModel.from_parameters(("J", "H"), M50[:2], WIDTH[:2])
        with pytest.raises(ValueError, match="requires band-based"):
            colors.fit_intrinsic_colors(completeness=other)
        with pytest.raises(ValueError, match="completeness must be"):
            colors.fit_intrinsic_colors(completeness="typo")

    def test_limits_not_counted(self):
        """Magnitudes without a valid error (limits) are not detections."""
        control, _ = _draw_population(np.random.default_rng(3), 20000)
        mags, errs = control.magnitudes, control.magnitude_errors
        missing = np.isnan(mags)
        fits = []
        for fill in (np.nan, 19.0):
            mags[missing], errs[missing] = fill, np.nan
            model = Photometry(
                dict(zip(BAND_NAMES, mags.T, strict=True)),
                dict(zip(BAND_NAMES, errs.T, strict=True)),
                EXTINCTION,
            ).fit_intrinsic_colors(n_components=1, random_state=0)
            fits.append([band.m50 for band in model.completeness.bands])
        np.testing.assert_array_equal(fits[0], fits[1])


class TestExtinctionLaw:
    def test_science_law_used_throughout(self, population_model):
        """With a science law differing from the control field's, the dimming
        of the population must follow the science law, as the colors do."""
        import copy

        model, rng = population_model
        other_law = copy.copy(model)
        other_law.band_extinction = np.array([3.0, 1.8, 1.0])
        science, _ = _draw_population(rng, 2000, extinction=1.0)
        a_grid = np.arange(-1.0, 4.0, 0.1)
        for kwargs in ({}, {"adaptive_method": "iterative"}):
            np.testing.assert_array_equal(
                other_law.posterior(science, adaptive=True, **kwargs).mean(),
                model.posterior(science, adaptive=True, **kwargs).mean(),
            )
        np.testing.assert_array_equal(
            other_law.posterior_grid(science, a_grid, adaptive=True),
            model.posterior_grid(science, a_grid, adaptive=True),
        )


class TestChunking:
    """Bounded memory: results are identical for any chunk size."""

    def test_chunk_size_invariance(self, population_model, monkeypatch):
        from pnicer import posterior

        model, rng = population_model
        science, _ = _draw_population(rng, 3000, extinction=1.0)
        a_grid = np.arange(-1.0, 5.0, 0.1)

        def evaluate():
            exact = model.posterior(science, adaptive=True)
            iterative = model.posterior(
                science, adaptive=True, adaptive_method="iterative"
            )
            return (
                *(exact.means, exact.variances, exact.log_weights, exact.log_evidence),
                iterative.log_weights,
                exact.pdf(a_grid),
                model.posterior_grid(science, a_grid, adaptive=True),
                model.posterior_grid(science, a_grid),
            )

        reference = evaluate()
        for max_elements in (1, 100_000):
            monkeypatch.setattr(posterior, "_MAX_ELEMENTS", max_elements)
            for chunked, full in zip(evaluate(), reference, strict=True):
                np.testing.assert_array_equal(chunked, full)

    def test_quadrature_memory(self, population_model, monkeypatch):
        """The quadrature nodes of all sources are never held at once: 600 MB
        peak for this case, of which 340 MB are the population weights;
        1170 MB in version 2.1."""
        import tracemalloc

        from pnicer import posterior

        model, _ = population_model
        n = 1_000_000
        science = Photometry(
            magnitudes={b: np.full(n, 14.0) for b in BAND_NAMES},
            errors={b: np.full(n, 0.05) for b in BAND_NAMES},
            extinction=EXTINCTION,
        )
        monkeypatch.setattr(posterior, "_MAX_ELEMENTS", 1 << 20, raising=False)
        tracemalloc.start()
        model.posterior(science, adaptive=True)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < 800e6

    def test_grid_memory(self, population_model, monkeypatch):
        """Besides its output, `posterior_grid` holds no array of that size:
        the peak was 7 times the output before the normalization was chunked."""
        import tracemalloc

        from pnicer import posterior

        model, _ = population_model
        n, a_grid = 20_000, np.linspace(-1.0, 5.0, 301)
        science = Photometry(
            magnitudes={b: np.full(n, 14.0) for b in BAND_NAMES},
            errors={b: np.full(n, 0.05) for b in BAND_NAMES},
            extinction=EXTINCTION,
        )
        monkeypatch.setattr(posterior, "_MAX_ELEMENTS", 1 << 18)
        tracemalloc.start()
        pdf = model.posterior_grid(science, a_grid)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        np.testing.assert_allclose(pdf.sum(axis=1), 1.0)
        assert peak < 1.5 * pdf.nbytes


class TestPnicerEntryPoint:
    def test_completeness_forwarded(self):
        """science.pnicer(control, completeness=...) must reach the fit."""
        control, _ = _draw_population(np.random.default_rng(3), 5000)
        science, _ = _draw_population(np.random.default_rng(4), 500, extinction=1.0)
        completeness = CompletenessModel.from_parameters(BAND_NAMES, M50, WIDTH)
        fit = {"n_components": 2, "random_state": 0, "completeness": completeness}
        direct = science.pnicer(control, adaptive=True, **fit)
        model = control.fit_intrinsic_colors(**fit)
        np.testing.assert_array_equal(
            direct.mean(), model.posterior(science, adaptive=True).mean()
        )


class TestGuards:
    def test_deep_extinction_stays_finite(self, population_model):
        """Sources far beyond the completeness cliff must keep a finite
        adaptive posterior (population frozen at the last constrained grid
        point) instead of turning NaN."""
        model, _ = population_model
        science = Photometry(
            magnitudes={
                "J": np.array([12.0 + 9.0 * 2.5]),
                "H": np.array([11.5 + 9.0 * 1.55]),
                "Ks": np.array([11.3 + 9.0 * 1.0]),
            },
            errors={b: np.array([0.05]) for b in BAND_NAMES},
            extinction=EXTINCTION,
        )
        post = model.posterior(
            science, adaptive=True, a_grid=np.arange(-2.0, 12.0, 0.02)
        )
        assert np.isfinite(post.mean()[0])
        assert 8.0 < post.mean()[0] < 10.0

    def test_iterative_25_source_field(self, population_model):
        """Regression: N equal to the default grid size must not transpose
        the weights (shape-sniffing bug)."""
        model, _ = population_model
        rng = np.random.default_rng(11)
        science, _ = _draw_population(rng, 60)
        # trim to exactly 25 usable sources = default iterative grid length
        keep = np.zeros(science.n_sources, dtype=bool)
        keep[:25] = True
        science25 = Photometry(
            magnitudes=dict(zip(BAND_NAMES, science.magnitudes[keep].T, strict=True)),
            errors=dict(zip(BAND_NAMES, science.magnitude_errors[keep].T, strict=True)),
            extinction=EXTINCTION,
        )
        post = model.posterior(science25, adaptive=True, adaptive_method="iterative")
        plain = model.posterior(science25)
        good = np.isfinite(post.mean()) & np.isfinite(plain.mean())
        # Iterative re-weighting shifts estimates only mildly at A ~ 0
        assert np.nanmedian(np.abs(post.mean()[good] - plain.mean()[good])) < 0.3

    def test_adaptive_requires_completeness(self, rng):
        control, _ = _draw_population(np.random.default_rng(3), 5000)
        model = control.fit_intrinsic_colors(
            n_components=2, random_state=0, completeness=None
        )
        science, _ = _draw_population(np.random.default_rng(4), 100)
        with pytest.raises(ValueError, match="Adaptive correction requires"):
            model.posterior(science, adaptive=True)
