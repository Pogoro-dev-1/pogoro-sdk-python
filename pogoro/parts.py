"""Helpers for code running inside a job that may run as parts.

Pogoro may run a CPU job whose command reads PGR_PART_INDEX or PGR_PART_COUNT
as several parts on separate machines at once, when no single machine can run
it (the caller never chooses this). Every part runs the same command with the same inputs, and
the platform tells each one which part it is through two environment
variables, PGR_PART_INDEX (from 0) and PGR_PART_COUNT. When the job runs whole
on one machine they are not set, and the job is part 0 of 1.

    import pogoro

    index, count = pogoro.part()
    for video in pogoro.my_share(sorted(all_videos)):
        ...

Standard library only, so the same few lines can be copied into a job that
does not install this package: read the two variables, default 0 and 1.
"""

from __future__ import annotations

import os
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple, TypeVar, Union

__all__ = ["part", "my_share", "share_bounds", "PART_INDEX_ENV", "PART_COUNT_ENV"]

PART_INDEX_ENV = "PGR_PART_INDEX"
PART_COUNT_ENV = "PGR_PART_COUNT"

T = TypeVar("T")


def part(env: Optional[Mapping[str, str]] = None) -> Tuple[int, int]:
    """(index, count) of this part: (0, 1) when the job is not split. A value
    that is missing or does not make sense counts as not split."""
    env = os.environ if env is None else env
    try:
        index = int(str(env.get(PART_INDEX_ENV, "")).strip())
        count = int(str(env.get(PART_COUNT_ENV, "")).strip())
    except ValueError:
        return 0, 1
    if count < 1 or not 0 <= index < count:
        return 0, 1
    return index, count


def share_bounds(total: int, index: int, count: int) -> Tuple[int, int]:
    """[start, end) of part `index` of `count` over `total` items: consecutive
    slices whose sizes differ by at most one, the larger ones first."""
    if count < 1 or not 0 <= index < count:
        raise ValueError(f"part {index} of {count} does not exist")
    size, extra = divmod(max(0, total), count)
    start = index * size + min(index, extra)
    return start, start + size + (1 if index < extra else 0)


def my_share(items: Union[Sequence[T], Iterable[T]], *, index: Optional[int] = None,
             count: Optional[int] = None) -> List[T]:
    """This part's consecutive slice of `items`. Every part must see the same
    items in the same order (sort file lists first); together the parts cover
    each item exactly once. Not split: every item. `index` and `count`
    override `part()`, for tests."""
    seq = list(items)
    if index is None or count is None:
        i, n = part()
        index = i if index is None else index
        count = n if count is None else count
    start, end = share_bounds(len(seq), index, count)
    return seq[start:end]
