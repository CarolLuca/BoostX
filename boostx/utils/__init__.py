from __future__ import annotations

from itertools import tee
from typing import Iterable, Iterator, Tuple, TypeVar

T = TypeVar("T")


def pairwise(iterable: Iterable[T]) -> Iterator[Tuple[T, T]]:
    """
    Return successive overlapping pairs taken from the input iterable.

    Equivalent to itertools.pairwise (Python 3.10+) and networkx.utils.pairwise.
    """
    a, b = tee(iterable)
    next(b, None)
    return zip(a, b)


__all__ = ["pairwise"]
