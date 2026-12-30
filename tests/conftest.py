import numpy as np
import pytest


@pytest.fixture
def rng():
    """A generator with the same state for every test."""
    return np.random.default_rng(0)
