from pathlib import Path

import pytest

from connectome_gnn.data import load_connectome

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def cx():
    return load_connectome(FIXTURES)
