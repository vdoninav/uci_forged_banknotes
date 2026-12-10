"""Pattern structures: descriptions with a meet (similarity) operation.

A pattern structure is ``(G, (D, meet), delta)``: objects ``G``, a set of
descriptions ``D`` that is a meet-semilattice, and ``delta`` mapping each
object to its description. The meet of two descriptions is the most specific
description that generalises both. It induces the generality order

    c ⊑ d   iff   c meet d = c        ("c is more general than d").

A pattern ``c`` *covers* an object ``g`` iff ``c ⊑ delta(g)``. Classification is
formulated with nothing but ``delta`` and ``meet``: for a query ``q`` and a
labelled training object ``s`` the local pattern is ``delta(q) meet delta(s)``,
and the training objects it covers are its evidence (see
``candidate_generation``).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from functools import reduce
from typing import Generic, Iterable, Sequence, TypeVar

from .descriptions import IntervalDescription, delta_interval, delta_set

D = TypeVar("D")


class PatternStructure(ABC, Generic[D]):
    """A description space with a meet operation."""

    @abstractmethod
    def delta(self, obj) -> D:
        """Description of one object."""

    @abstractmethod
    def meet(self, a: D, b: D) -> D:
        """Most specific description that generalises both ``a`` and ``b``."""

    def meet_all(self, descriptions: Iterable[D]) -> D:
        """Meet of a non-empty collection (the common description of a group)."""
        return reduce(self.meet, descriptions)

    def subsumes(self, general: D, specific: D) -> bool:
        """``general ⊑ specific``, defined through the meet alone."""
        return self.meet(general, specific) == general

    def covers(self, pattern: D, description: D) -> bool:
        """True iff an object with this description satisfies the pattern."""
        return self.subsumes(pattern, description)

    def extent(self, pattern: D, descriptions: Sequence[D]) -> list[int]:
        """Positions of the objects covered by ``pattern``."""
        return [i for i, description in enumerate(descriptions) if self.covers(pattern, description)]


class IntervalPatternStructure(PatternStructure[IntervalDescription]):
    """Interval vectors; the meet is the smallest box containing both operands.

    ``[a, b] meet [c, d] = [min(a, c), max(b, d)]`` component-wise. A box is more
    general than another iff it contains it, so a box covers an object iff the
    object's point lies inside the box.
    """

    def delta(self, obj) -> IntervalDescription:
        return delta_interval(obj)

    def meet(self, a: IntervalDescription, b: IntervalDescription) -> IntervalDescription:
        if a.dim != b.dim:
            raise ValueError("descriptions have different numbers of components")
        return IntervalDescription(
            tuple(min(x, y) for x, y in zip(a.lo, b.lo)),
            tuple(max(x, y) for x, y in zip(a.hi, b.hi)),
        )


class SetPatternStructure(PatternStructure[frozenset]):
    """Attribute sets (classical FCA); the meet is set intersection.

    A set of attributes is more general than another iff it is a subset of it,
    so a pattern covers an object iff the object has every attribute in it.
    """

    def delta(self, obj) -> frozenset:
        return delta_set(obj)

    def meet(self, a: frozenset, b: frozenset) -> frozenset:
        return a & b
