import os

import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory):
    from palmprint.data import write_synthetic_dataset

    return write_synthetic_dataset(tmp_path_factory.mktemp("palms"), identities=6, per_session=3)
