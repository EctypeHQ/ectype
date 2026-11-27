"""Statistical models. Importing this package registers every built-in model kind."""

from ectype.models import (  # noqa: F401  (registration side effects)
    copulas,
    marginals,
    mixtures,
    vines,
)
