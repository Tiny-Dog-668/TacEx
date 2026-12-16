"""Version-aware fixed-grid evaluation; v3=1300 points, retained v0/v1/v2=800.

This alias keeps the original CLI arguments and shares its single implementation.
"""

import evaluate_800  # noqa: F401  (the shared entrypoint runs and closes Isaac)
