from __future__ import annotations

import warnings


# Third-party protobuf container deprecations currently come from the generated
# Upstox market-data runtime import path. They are dependency noise in the test
# suite, not project-code regressions, so keep pytest output focused on real
# local warnings.
warnings.filterwarnings(
    "ignore",
    message=r"Type google\._upb\._message\.(MessageMapContainer|ScalarMapContainer) uses PyType_Spec with a metaclass that has custom tp_new\..*",
    category=DeprecationWarning,
)
