"""Science sources observed in combinations of bands the control field lacks."""

import warnings

import numpy as np
import pytest

from pnicer import Colors, Photometry
from pnicer.completeness import CompletenessModel

BANDS = ("J", "H", "Ks")
LAW = {"J": 2.5, "H": 1.55, "Ks": 1.0}
A_GRID = np.linspace(-2.0, 4.0, 601)


def _photometry(rng, patterns, n=1000, extinction=0.0):
    """`n` sources for each pattern of observed bands, e.g. (1, 0, 1)."""
    observed = np.repeat(np.array(patterns, dtype=bool), n, axis=0)
    ks = rng.uniform(11, 14, len(observed))
    h = ks + rng.normal(0.2, 0.05, ks.size)
    j = h + rng.normal(0.6, 0.1, ks.size)
    mags = np.column_stack([j, h, ks]) + extinction * np.array(list(LAW.values()))
    mags += rng.normal(0, 0.03, mags.shape)
    mags[~observed] = np.nan
    return Photometry(
        dict(zip(BANDS, mags.T, strict=True)),
        dict.fromkeys(BANDS, np.full(ks.size, 0.03)),
        LAW,
    )


def _estimates(science, control, **kwargs):
    """Extinctions by every method that relies on the deconvolved fit, and the
    warnings of each."""
    completeness = CompletenessModel.from_parameters(
        control.band_names,
        np.full(control.n_bands, 17.0),
        np.full(control.n_bands, 0.3),
    )
    model = control.fit_intrinsic_colors(
        n_components=1, random_state=0, completeness=completeness, tol=1e-10
    )

    def grid(**options):
        pdf = model.posterior_grid(science, A_GRID, **options)
        return pdf @ A_GRID

    iterative = {"adaptive": True, "adaptive_method": "iterative"}
    methods = {
        "nicer": lambda: (
            science.nicer(control, control_method="deconvolved").extinction
        ),
        "plain": lambda: model.posterior(science).mean(),
        "exact": lambda: model.posterior(science, adaptive=True).mean(),
        "iterative": lambda: model.posterior(science, **iterative).mean(),
        "grid": grid,
        "adaptive grid": lambda: grid(adaptive=True),
    }
    for name, method in methods.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            yield name, method(), [str(w.message) for w in caught]


def test_band_missing_in_control(rng):
    """J and Ks calibrate J - Ks; the deconvolved NICER rejected all sources."""
    control = _photometry(rng, [(1, 0, 1)])
    science = _photometry(rng, [(1, 0, 1), (1, 1, 1)], extinction=1.0)
    for name, ext, messages in _estimates(science, control):
        assert np.isfinite(ext[:1000]).all(), name
        assert abs(ext[:1000].mean() - 1.0) < 0.02, name
        assert np.isnan(ext[1000:]).all(), name
        assert len(messages) == 1 and "(J, H, Ks): 1000" in messages[0], name


def test_bands_only_in_disjoint_sources(rng):
    """The correlation of J - H and H - Ks is not determined."""
    control = _photometry(rng, [(1, 1, 0), (0, 1, 1)])
    patterns = [(1, 1, 0), (0, 1, 1), (1, 1, 1), (1, 0, 1)]
    science = _photometry(rng, patterns, extinction=1.0)
    for name, ext, messages in _estimates(science, control):
        assert np.isfinite(ext[:2000]).all(), name
        for part in (ext[:1000], ext[1000:2000]):
            assert abs(part.mean() - 1.0) < 0.03, name
        assert np.isnan(ext[2000:]).all(), name
        assert len(messages) == 1, name
        assert "(J, H, Ks): 1000" in messages[0] and "(J, Ks): 1000" in messages[0]


def test_covered_by_more_bands(rng):
    """Control sources with all bands cover every pattern."""
    control = _photometry(rng, [(1, 1, 1)])
    science = _photometry(rng, [(1, 1, 0), (0, 1, 1), (1, 1, 1), (1, 0, 1)])
    for name, ext, messages in _estimates(science, control):
        assert np.isfinite(ext).all() and not messages, name


def test_colors_covered_by_photometry(rng):
    """The criterion is a property of the color combinations: control sources
    in J and Ks do not constrain J - H and H - Ks separately."""
    names = ("J-H", "H-Ks")
    science = Colors(
        {"J-H": np.array([0.6, np.nan, 0.6]), "H-Ks": np.array([np.nan, 0.2, 0.2])},
        dict.fromkeys(names, np.full(3, 0.05)),
        {"J-H": 0.95, "H-Ks": 0.55},
    )
    for patterns, expected in (
        ([(1, 0, 1)], [False, False, False]),
        ([(1, 0, 1), (1, 1, 0)], [True, False, False]),
        ([(1, 1, 1)], [True, True, True]),
    ):
        model = _photometry(rng, patterns).fit_intrinsic_colors(
            n_components=1, completeness=None
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ext = model.posterior(science).mean()
        np.testing.assert_array_equal(np.isfinite(ext), expected)


def test_criterion_is_common_detection(rng):
    """For magnitudes: some control source has all bands of the pattern."""
    from pnicer.photometry import covered_groups, stack_projections

    n_bands = 5
    names = [f"b{i}" for i in range(n_bands)]
    mags = rng.normal(15, 1, (8, n_bands))
    control_obs = rng.random((8, n_bands)) < 0.4
    every = np.array(list(np.ndindex(*(2,) * n_bands)), dtype=bool)

    def photometry(observed, values):
        return Photometry(
            dict(zip(names, np.where(observed, values, np.nan).T, strict=True)),
            dict.fromkeys(names, np.full(len(observed), 0.05)),
            dict(zip(names, np.linspace(3, 1, n_bands), strict=True)),
        )

    control = photometry(control_obs, mags)
    science = photometry(every, rng.normal(15, 1, every.shape))
    with pytest.warns(RuntimeWarning, match="No estimate"):
        groups = covered_groups(science, stack_projections(control.pattern_groups()))
    covered = {int(i) for group in groups for i in group.indices}
    expected = {
        i
        for i, bands in enumerate(every)
        if bands.sum() > 1 and any(row[bands].all() for row in control_obs)
    }
    assert covered == expected and 0 < len(covered) < 26
