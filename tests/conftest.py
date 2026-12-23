from pathlib import Path

import numpy as np
import pytest

BASELINE_DIR = Path(__file__).parent.parent / "verifications" / "baseline_v1"


@pytest.fixture(scope="session")
def orion():
    from pnicer.demo import load_orion

    return load_orion()


@pytest.fixture(scope="session")
def control():
    from pnicer.demo import load_control

    return load_control()


@pytest.fixture(scope="session")
def legacy_control(control):
    """The control field as used by the original implementation, whose NICER
    statistics included all finite magnitudes: every error is valid."""
    from pnicer import Photometry

    bands = control.band_names
    return Photometry(
        dict(zip(bands, control.magnitudes.T, strict=True)),
        dict.fromkeys(bands, np.ones(control.n_sources)),
        dict(zip(bands, control.extinction_vector, strict=True)),
        coordinates=control.coordinates,
    )


@pytest.fixture(scope="session")
def baseline_dir():
    if not BASELINE_DIR.exists():
        pytest.skip("Legacy baseline outputs not available on this machine")
    return BASELINE_DIR


@pytest.fixture
def rng():
    """Fresh generator per test: results do not depend on test order."""
    return np.random.default_rng(20260702)
