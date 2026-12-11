import numpy as np
import pytest
import tifffile


def write_series(folder, volume):
    folder.mkdir(parents=True, exist_ok=True)
    for z, plane in enumerate(volume):
        tifffile.imwrite(folder / f"Z{z:04d}.tif", plane)
    return folder


@pytest.fixture
def rng():
    return np.random.default_rng(0)
