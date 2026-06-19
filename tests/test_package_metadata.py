from importlib.metadata import version

import bayesgraph_optimizer


def test_package_exports_version():
    assert bayesgraph_optimizer.__version__
    assert version("bayesgraph-optimizer") == bayesgraph_optimizer.__version__
