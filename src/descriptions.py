"""Object descriptions.

A pattern structure needs a description for every object. Two description
spaces are implemented:

* interval vectors (used for all experiments): an object with numerical values
  ``x = (x_1, ..., x_d)`` is described by ``d`` singleton intervals
  ``delta(x) = ([x_1, x_1], ..., [x_d, x_d])``;
* attribute sets (classical FCA, used only to show that the same lazy scheme
  works for another description space): an object is a ``frozenset`` of the
  binary attributes it has.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class IntervalDescription:
    """A vector of closed intervals ``[lo_j, hi_j]``, i.e. an axis-parallel box."""

    lo: tuple[float, ...]
    hi: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.lo) != len(self.hi):
            raise ValueError("lo and hi must have the same length")
        if not all(low <= high for low, high in zip(self.lo, self.hi)):  # also rejects NaN bounds
            raise ValueError("every interval needs lo <= hi (missing values have no interval description)")

    @classmethod
    def from_point(cls, x: Iterable[float]) -> "IntervalDescription":
        """``delta(x)``: the description of one object, made of singleton intervals."""
        values = tuple(float(v) for v in x)
        return cls(values, values)

    @classmethod
    def from_bounds(cls, lo: Iterable[float], hi: Iterable[float]) -> "IntervalDescription":
        return cls(tuple(float(v) for v in lo), tuple(float(v) for v in hi))

    @property
    def dim(self) -> int:
        return len(self.lo)

    @property
    def widths(self) -> tuple[float, ...]:
        return tuple(high - low for low, high in zip(self.lo, self.hi))

    def contains(self, x: Sequence[float]) -> bool:
        """True iff the point ``x`` lies inside the box (bounds are inclusive)."""
        return all(low <= value <= high for low, value, high in zip(self.lo, x, self.hi))

    def format(self, names: Sequence[str] | None = None, spec: str = "g") -> str:
        """Readable form: ``[2, 3] × [6, 6]`` or ``speed ∈ [2, 3], runtime ∈ [6, 6]``."""
        parts = [f"[{format(low, spec)}, {format(high, spec)}]" for low, high in zip(self.lo, self.hi)]
        if names is None:
            return " × ".join(parts)
        return ", ".join(f"{name} ∈ {part}" for name, part in zip(names, parts))

    def __str__(self) -> str:
        return self.format()


def delta_interval(x: Iterable[float]) -> IntervalDescription:
    """Description of a numerical object: one singleton interval per value."""
    return IntervalDescription.from_point(x)


def delta_set(attributes: Iterable[object]) -> frozenset:
    """Description of an object given by the binary attributes it has."""
    return frozenset(attributes)
