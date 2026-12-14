"""Disjoint-set (Union-Find) data structure.

Extracted from 31 programs that use find/union for Kruskal's MST or
connectivity tracking during maze generation.
"""

from __future__ import annotations


class UnionFind:
    """Union-Find with path compression and union-by-rank.

    Usage:
        uf = UnionFind(n)
        uf.union(0, 1)
        assert uf.find(0) == uf.find(1)

    Args:
        n: Number of elements (0-indexed).
    """

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, u: int) -> int:
        """Find the representative of element *u* with path compression."""
        while self.parent[u] != u:
            self.parent[u] = self.parent[self.parent[u]]
            u = self.parent[u]
        return u

    def union(self, u: int, v: int) -> bool:
        """Merge the sets containing *u* and *v*.

        Returns:
            True if a merge happened; False if they were already in the same set.
        """
        ru, rv = self.find(u), self.find(v)
        if ru == rv:
            return False
        if self.rank[ru] < self.rank[rv]:
            ru, rv = rv, ru
        self.parent[rv] = ru
        if self.rank[ru] == self.rank[rv]:
            self.rank[ru] += 1
        return True

    def connected(self, u: int, v: int) -> bool:
        """Check if *u* and *v* are in the same set."""
        return self.find(u) == self.find(v)
