"""Smoke test: the package and its paper-critical dependencies import."""

import herding_ricci


def test_package_imports():
    assert herding_ricci.__version__ == "0.1.0"


def test_core_dependencies_available():
    import networkx  # graph construction
    import numpy  # noqa: F401
    import ot  # exact LP Wasserstein-1 (ot.emd) -- required, never Sinkhorn
    import scipy  # noqa: F401

    assert hasattr(ot, "emd")
    assert networkx is not None
