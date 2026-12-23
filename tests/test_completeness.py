import numpy as np
import pytest
from scipy.special import erfc

from pnicer.completeness import BandCompleteness, CompletenessModel, _fit_band


def _draw_counts(rng, n, alpha, m50, width, m_min=8.0, m_max=20.0):
    """Rejection-sample magnitudes from N(m) ~ 10^(alpha m) * c(m)."""

    def density(m):
        return 10.0 ** (alpha * m) * 0.5 * erfc((m - m50) / (np.sqrt(2) * width))

    grid = np.linspace(m_min, m_max, 1000)
    peak = density(grid).max()
    out = []
    while len(out) < n:
        m = rng.uniform(m_min, m_max, size=4 * n)
        keep = rng.uniform(0, peak, size=4 * n) < density(m)
        out.extend(m[keep][: n - len(out)])
    return np.array(out)


class TestCompletenessFit:
    def test_recovers_injected_parameters(self, rng):
        mags = _draw_counts(rng, 30000, alpha=0.33, m50=16.5, width=0.4)
        fit = _fit_band(mags, bin_width=0.25)
        assert abs(fit.m50 - 16.5) < 0.1
        assert abs(fit.width - 0.4) < 0.15
        assert abs(fit.alpha - 0.33) < 0.03

    def test_model_fit_multi_band(self, rng):
        mags = np.column_stack(
            [
                _draw_counts(rng, 8000, 0.3, 16.8, 0.3),
                _draw_counts(rng, 8000, 0.33, 16.2, 0.35),
            ]
        )
        model = CompletenessModel.fit(mags, ("J", "H"))
        assert abs(model.bands[0].m50 - 16.8) < 0.15
        assert abs(model.bands[1].m50 - 16.2) < 0.15

    def test_invalid_parameters(self):
        def build(names, m50=(17.0, 16.0), width=(0.3, 0.3)):
            return CompletenessModel.from_parameters(names, m50, width)

        assert build(["J", "Ks"]).band_names == ("J", "Ks")
        with pytest.raises(ValueError, match="differ in length"):
            build(("J", "Ks"), m50=(17.0,), width=(0.3,))
        with pytest.raises(ValueError, match="1 band names for 2"):
            CompletenessModel(("J",), build(("J", "Ks")).bands)
        for bad in (0.0, -0.3, np.nan, np.inf):
            with pytest.raises(ValueError, match="widths must be"):
                build(("J", "Ks"), width=(0.3, bad))


class TestSurvival:
    def test_zero_extinction_is_unity(self):
        model = CompletenessModel.from_parameters(
            ("J", "Ks"), m50=np.array([17.0, 16.0]), width=np.array([0.3, 0.3])
        )
        mags = np.array([[14.0, 13.5], [16.5, 15.8]])
        observed = np.ones_like(mags, dtype=bool)
        s = model.survival(mags, observed, np.array([2.5, 1.0]), np.array([0.0]))
        np.testing.assert_allclose(s[:, 0], 1.0)

    def test_population_frozen_below_zero_extinction(self):
        """Also for sources fainter than the completeness floor."""
        model = CompletenessModel.from_parameters(("Ks",), [16.0], [0.3])
        mags = np.array([[14.0], [16.0], [16.9]])
        s = model.survival(
            mags, np.ones((3, 1), bool), np.ones(1), np.array([-3.0, -1.0, 0.0])
        )
        faint = model.bands[0](16.9) / 0.01
        assert faint < 0.2
        np.testing.assert_allclose(s, np.outer([1.0, 1.0, faint], np.ones(3)))

    def test_monotone_decreasing(self):
        model = CompletenessModel.from_parameters(
            ("J", "Ks"), m50=np.array([17.0, 16.0]), width=np.array([0.3, 0.3])
        )
        mags = np.array([[15.5, 15.0]])
        observed = np.ones_like(mags, dtype=bool)
        a_grid = np.linspace(0, 3, 13)
        s = model.survival(mags, observed, np.array([2.5, 1.0]), a_grid)[0]
        assert np.all(np.diff(s) <= 1e-12)
        assert s[-1] < 0.01  # deep extinction kills faint sources

    def test_bright_sources_survive(self):
        model = CompletenessModel.from_parameters(
            ("J", "Ks"), m50=np.array([17.0, 16.0]), width=np.array([0.3, 0.3])
        )
        mags = np.array([[10.0, 9.5]])
        observed = np.ones_like(mags, dtype=bool)
        s = model.survival(mags, observed, np.array([2.5, 1.0]), np.array([2.0]))
        assert s[0, 0] > 0.99

    def test_missing_bands_ignored(self):
        model = CompletenessModel.from_parameters(
            ("J", "Ks"), m50=np.array([17.0, 16.0]), width=np.array([0.3, 0.3])
        )
        # J is at the detection limit but unobserved -> must not contribute
        mags = np.array([[19.0, 12.0]])
        observed = np.array([[False, True]])
        s = model.survival(mags, observed, np.array([2.5, 1.0]), np.array([1.0]))
        assert s[0, 0] > 0.99


class TestValidation:
    @pytest.mark.parametrize("floor", [0.0, -1.0, np.nan, 1.5])
    def test_floor(self, floor):
        """A floor of zero gave infinite weights for faint sources."""
        model = CompletenessModel.from_parameters(("Ks",), [16.0], [0.3])
        mags, observed = np.array([[40.0]]), np.ones((1, 1), bool)
        with pytest.raises(ValueError, match="floor must be"):
            model.survival(mags, observed, np.ones(1), np.zeros(1), floor=floor)
        s = model.survival(mags, observed, np.ones(1), np.zeros(1), floor=1.0)
        assert np.isfinite(s).all()

    @pytest.mark.parametrize(
        "m50, width, match",
        [
            (np.nan, 0.3, "limits must be finite"),
            (np.inf, 0.3, "limits must be finite"),
            (16.0, np.nan, "widths must be"),
            (16.0, np.inf, "widths must be"),
            (16.0, 0.0, "widths must be"),
            (16.0, -0.3, "widths must be"),
        ],
    )
    def test_functions(self, tmp_path, m50, width, match):
        """However they are defined: directly, by parameters, or in a file."""
        with pytest.raises(ValueError, match=match):
            BandCompleteness(m50=m50, width=width, alpha=0.3, log_norm=0.0)
        with pytest.raises(ValueError, match=match):
            CompletenessModel.from_parameters(("J", "Ks"), [17.0, m50], [0.3, width])
        from pnicer import IntrinsicColorModel

        path = tmp_path / "model.npz"
        IntrinsicColorModel(
            weights=[1.0],
            means=[[0.6]],
            covariances=[[[0.01]]],
            color_names=("J-Ks",),
            reddening_vector=[1.5],
            band_names=("J", "Ks"),
            control_projections=np.ones((1, 1, 1)),
            completeness=CompletenessModel.from_parameters(
                ("J", "Ks"), [17.0, 16.0], [0.3, 0.3]
            ),
        ).save(path)
        with np.load(path) as data:
            content = dict(data)
        content["completeness_params"][1, :2] = m50, width
        np.savez(path, **content)
        with pytest.raises(ValueError, match=match):
            IntrinsicColorModel.load(path)


class TestScienceCompleteness:
    """Control and science fields of different depth."""

    BANDS = ("J", "Ks")
    WIDTH = np.array([0.3, 0.3])
    K = np.array([2.5, 1.0])
    CONTROL = CompletenessModel.from_parameters(BANDS, np.array([19.0, 18.0]), WIDTH)
    SCIENCE = CompletenessModel.from_parameters(BANDS, np.array([17.5, 17.0]), WIDTH)

    def test_ratio(self):
        mags = np.array([[14.0, 13.5], [17.5, 16.8], [18.5, 17.9]])
        observed = np.array([[True, True], [True, True], [False, True]])
        a_grid = np.array([-1.0, 0.0, 0.4])
        s = self.CONTROL.survival(mags, observed, self.K, a_grid, science=self.SCIENCE)
        for g, a in enumerate((0.0, 0.0, 0.4)):  # constant for A <= 0
            expected = np.ones(3)
            for b in range(2):
                ratio = self.SCIENCE.bands[b](mags[:, b] + a * self.K[b])
                ratio = ratio / self.CONTROL.bands[b](mags[:, b])
                expected *= np.where(observed[:, b], ratio, 1.0)
            np.testing.assert_allclose(s[:, g], expected, rtol=1e-10)
        # A deeper science field holds more faint objects than the control
        deeper = self.SCIENCE.survival(
            mags, observed, self.K, np.zeros(1), science=self.CONTROL
        )
        assert deeper[1, 0] > 1.5

    def test_same_model_reproduces_default(self):
        rng = np.random.default_rng(0)
        mags = np.column_stack([rng.uniform(12, 18.5, 500), rng.uniform(12, 17.5, 500)])
        observed = rng.random((500, 2)) < 0.8
        a_grid = np.linspace(-1, 3, 41)
        default = self.CONTROL.survival(mags, observed, self.K, a_grid)
        same = self.CONTROL.survival(
            mags, observed, self.K, a_grid, science=self.CONTROL
        )
        np.testing.assert_array_equal(same, default)

    def test_band_mismatch(self):
        other = CompletenessModel.from_parameters(("H", "Ks"), self.K, self.WIDTH)
        with pytest.raises(ValueError, match="do not match"):
            self.CONTROL.survival(
                np.zeros((1, 2)), np.ones((1, 2), bool), self.K, self.K, science=other
            )
