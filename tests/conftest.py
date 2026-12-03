import pytest

from src.preprocess import DATA_PATH, load_data


@pytest.fixture(scope="session")
def df():
    if not DATA_PATH.exists():
        pytest.fail("Dataset missing. Run: python scripts/download_data.py", pytrace=False)
    return load_data()
