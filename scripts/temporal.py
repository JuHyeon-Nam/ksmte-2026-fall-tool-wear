"""Log-probability smoothing for ordered, three-stage observations.

One instance belongs to one machining run. Never carry state across runs.
Uses only the Python standard library, including in the public example.
"""

from collections.abc import Iterable
from math import exp, isclose, isfinite, log, sqrt

DEFAULT_RETENTION = sqrt(0.5)


class StageHistory:
    """Blend current evidence with prior estimates. No labels or model updates."""

    def __init__(self, retention: float = DEFAULT_RETENTION):
        if not 0 <= retention < 1:
            raise ValueError("retention must be in [0, 1).")
        self.retention = retention
        self.reset()

    def reset(self) -> None:
        self._state: tuple[float, ...] | None = None

    def update(self, probabilities: Iterable[float]) -> tuple[float, ...]:
        p = tuple(float(value) for value in probabilities)
        if (
            len(p) != 3
            or not all(isfinite(v) and 0 <= v <= 1 for v in p)
            or not isclose(sum(p), 1.0, abs_tol=1e-10, rel_tol=0)
        ):
            raise ValueError("Expected three finite probabilities that sum to 1.")

        # Clamp zeros before taking logarithms. The first observation starts a run.
        current = tuple(log(max(v, 1e-12)) for v in p)
        if self._state is None:
            self._state = current
        else:
            weight = self.retention
            self._state = tuple(
                weight * old + (1.0 - weight) * new for old, new in zip(self._state, current)
            )

        shift = max(self._state)
        mass = tuple(exp(x - shift) for x in self._state)
        total = sum(mass)
        return tuple(v / total for v in mass)
