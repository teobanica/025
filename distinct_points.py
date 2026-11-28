"""Exact defect-zero certificates for outer order three. Requires NumPy."""

from itertools import permutations

import numpy as np


def prime(n):
    return n >= 2 and all(n % k for k in range(2, int(n ** 0.5) + 1))


def ranks(matrices, p):
    reduced = matrices.copy()
    count, size, _ = reduced.shape
    batches = np.arange(count)
    rank = np.zeros(count, dtype=int)
    inverse = np.array([0] + [pow(a, -1, p) for a in range(1, p)])
    for col in range(size):
        candidates = (np.arange(size) >= rank[:, None]) & (reduced[:, :, col] != 0)
        chosen = batches[candidates.any(axis=1)]
        top = rank[chosen]
        pivot = candidates[chosen].argmax(axis=1)
        pivot_rows = reduced[chosen, pivot].copy()
        reduced[chosen, pivot] = reduced[chosen, top]
        reduced[chosen, top] = pivot_rows
        unit_rows = pivot_rows * inverse[pivot_rows[:, col], None] % p
        factors = reduced[chosen, :, col] * (np.arange(size) > top[:, None])
        reduced[chosen] = (reduced[chosen] - factors[:, :, None] * unit_rows[:, None, :]) % p
        rank[chosen] += 1
    return rank


def compute(q):
    # Label q denotes infinity. The vector of finite label c is (1,2c).
    lines = [(1, 2 * c % q) for c in range(q)] + [(0, 1)]
    determinants = np.array([[(a * d - b * c) % q for c, d in lines] for a, b in lines])
    source = np.array([q, 0, 1])
    targets = np.array(list(permutations(range(2, q), 3)))
    pairs = [(i, j) for i in range(3) for j in range(3)]
    source_grid = np.array([source[i] for i, j in pairs])
    target_grid = np.column_stack([targets[:, j] for i, j in pairs])
    inverse_q = np.array([0] + [pow(a, -1, q) for a in range(1, q)])
    denominator = inverse_q[determinants[source_grid, target_grid]]
    pending = np.ones((q + 1, len(targets)), dtype=bool)
    required = np.array([9 - (np.any(source == x) | (targets == x).any(axis=1)).astype(int)
                         for x in range(q + 1)])
    # A larger reduction may lose rank. A full required minor at any prime certifies it.
    used = []
    for p in range(3 * q * 100 + 1, 3 * q * 160 + 2, 3 * q):
        if not prime(p):
            continue
        used.append(p)
        omega = next(a for a in range(2, p) if pow(a, 3, p) == 1)
        root = next(a for a in range(2, p) if pow(a, q, p) == 1)
        powers = np.array([pow(root, k, p) for k in range(q)])
        transform = np.array([[pow(omega, (i-k)*(j-l) % 3, p) * pow(3, -1, p) % p
                               for k, l in pairs] for i, j in pairs])
        for x in range(q + 1):
            ids = np.flatnonzero(pending[x])
            if not len(ids):
                continue
            exponents = determinants[x, target_grid[ids]] * determinants[source_grid, x] * denominator[ids] % q
            systems = np.broadcast_to(transform, (len(ids), 9, 9)).copy()
            diagonal = np.arange(9)
            systems[:, diagonal, diagonal] = (systems[:, diagonal, diagonal] - powers[exponents]) % p
            actual = ranks(systems, p)
            assert np.all(actual <= required[x, ids])
            pending[x, ids[actual == required[x, ids]]] = False
        if not pending.any():
            break
    assert not pending.any(), (q, np.count_nonzero(pending))
    print(f"q={q}  normalized configurations={len(targets)}  "
          f"nonzero directions checked={pending.size}  primes={used}")


if __name__ == "__main__":
    for q in (5, 7, 11, 13, 17, 19, 23, 29, 31):
        compute(q)
