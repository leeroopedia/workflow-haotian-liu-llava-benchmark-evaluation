"""Utilities for splitting data into chunks for multi-GPU parallel inference."""

import math
from typing import List, TypeVar

T = TypeVar("T")


def split_list(lst: List[T], n: int) -> List[List[T]]:
    """Split a list into n roughly equal-sized chunks.

    Args:
        lst: The list to split.
        n: Number of chunks to create.

    Returns:
        A list of n sublists.
    """
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst: List[T], n: int, k: int) -> List[T]:
    """Get the k-th chunk when splitting a list into n chunks.

    Args:
        lst: The list to split.
        n: Total number of chunks.
        k: Index of the chunk to return (0-based).

    Returns:
        The k-th chunk of the list.
    """
    chunks = split_list(lst, n)
    return chunks[k]
