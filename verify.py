"""Check the joint Wishart limit term by term, using only the Python 3 standard library.

Run python3 verify.py > verify.log. For each word and every Wick permutation
sigma, compare the rational rank of the original system with the criterion
on the cycles of pi = gamma sigma^{-1}. Positions are numbered from zero.
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
from math import gcd


def identity(n):
    return tuple(tuple(int(i == j) for j in range(n)) for i in range(n))


def multiply(a, b):
    cols = list(zip(*b))
    return tuple(tuple(sum(x*y for x, y in zip(row, col)) for col in cols)
                 for row in a)


def inverse(a):
    """Gauss-Jordan inverse for unimodular integer matrices."""
    n = len(a)
    rows = [list(map(Fraction, r + s)) for r, s in zip(a, identity(n))]
    for j in range(n):
        pos = next(i for i in range(j, n) if rows[i][j])
        rows[j], rows[pos] = rows[pos], rows[j]
        pivot = rows[j][j]
        rows[j] = [x/pivot for x in rows[j]]
        for i, row in enumerate(rows):
            if i != j and row[j]:
                rows[i] = [x-row[j]*y for x, y in zip(row, rows[j])]
    if any(x.denominator != 1 for row in rows for x in row[n:]):
        raise ValueError("matrix is not unimodular")
    return tuple(tuple(map(int, row[n:])) for row in rows)


def rank(rows):
    """Exact rank over Q by sparse, fraction-free integer elimination."""
    pivots = {}
    for row in rows:
        while row:
            j = min(row)
            if j not in pivots:
                pivots[j] = row
                break
            ref = pivots[j]
            a, b = ref[j], row[j]
            d = gcd(a, b)
            a, b = a//d, b//d
            if a != 1:
                row = {k: a*x for k, x in row.items()}
            for k, x in ref.items():
                y = row.get(k, 0) - b*x
                if y:
                    row[k] = y
                else:
                    row.pop(k, None)
    return len(pivots)


def equations(word, sigma):
    """v_r = g_r (i_{sigma(r)}, j_{r+1}), v_r = (i_r,j_r)."""
    size = len(word[0])
    h = size//2
    for r, g in enumerate(word):
        for c, coeffs in enumerate(g):
            row = {size*r+c: 1}
            for k, val in enumerate(coeffs):
                if val:
                    u = sigma[r] if k < h else (r+1) % len(word)
                    col = size*u + k
                    row[col] = row.get(col, 0) - val
            yield {k: x for k, x in row.items() if x}


def cycles(perm):
    """List cycles starting at their least elements."""
    result = []
    used = set()
    for i in range(len(perm)):
        if i not in used:
            block = []
            while i not in used:
                used.add(i)
                block.append(i)
                i = perm[i]
            result.append(block)
    return result


def crossing(c, d):
    """Here c,d are disjoint increasing lists."""
    return any(d[0] < x < d[-1] for x in c) and any(
        c[0] < y < c[-1] for y in d)


def criterion(word):
    """Precompute the prefix data independently of rank computations."""
    size = len(word[0])
    h = size//2
    unit = identity(size)
    a = unit
    prefixes = []
    colors = []
    for g in word:
        prefixes.append(a)
        colors.append((tuple(row[:h] for row in a), inverse(a)[:h]))
        a = multiply(a, g)
    if a != unit:
        return lambda blocks: False
    compatible = set()
    for i, j in combinations(range(len(word)), 2):
        rel = multiply(inverse(prefixes[i]), prefixes[j])
        if all(rel[u][v] == 0 for u in range(size) for v in range(size)
               if (u < h) == (v < h)):
            compatible.add((i, j))

    def test(blocks):
        for c in blocks:
            if c != sorted(c) or any(colors[i] != colors[c[0]] for i in c):
                return False
        for c, d in combinations(blocks, 2):
            if (c[0], d[0]) not in compatible and crossing(c, d):
                return False
        return True

    return test


def check(label, word):
    p, h = len(word), len(word[0])//2
    test = criterion(word)
    coeffs = Counter()
    count = 0
    for sigma in permutations(range(p)):
        pi = [0]*p
        for r, s in enumerate(sigma):
            pi[s] = (r+1) % p
        blocks = cycles(pi)
        nullity = 2*h*p - rank(equations(word, sigma))
        exponent = nullity - h*(p+2-len(blocks))
        if exponent > 0 or (exponent == 0) != test(blocks):
            raise AssertionError((label, sigma, pi, exponent, test(blocks)))
        if exponent == 0:
            coeffs[len(cycles(sigma))] += 1
        count += 1
    poly = " + ".join(f"{coeffs[k]} l^{k}" for k in sorted(coeffs)) or "0"
    print(f"{label:23s} {h:1d} {p:1d} {count:6d}   {poly}")
    return count


def double(a, b):
    """Act by a on (i1,j1) and by b on (i2,j2), in order i1,i2,j1,j2."""
    return tuple(tuple((a, b)[i % 2][i//2][j//2] if i % 2 == j % 2 else 0
                       for j in range(4)) for i in range(4))


def examples():
    f = ((0, 1), (1, 0))
    r = ((0, 1), (-1, -1))
    j = ((0, 1), (-1, 0))
    s = ((0, 1), (-1, 1))
    cat = ((2, 1), (1, 1))
    u = ((1, 1), (0, 1))
    d = ((1, 0), (0, -1))
    for p in (2, 4, 6, 8):
        yield "flip", (f,)*p
    for p in range(2, 7):
        yield "order 3", (r,)*p
    yield "order 3  11**1*", (r, r, inverse(r), inverse(r), r, inverse(r))
    yield "order 4", (j,)*8
    yield "conjugate order 4", (multiply(multiply(u, j), inverse(u)),)*8
    for name, g in (("order 3", r), ("order 4", j), ("order 6", s),
                    ("cat", cat), ("shear", u), ("diag(1,-1)", d),
                    ("conjugate flip", multiply(multiply(u, f), inverse(u))),
                    ("conjugate order 4", multiply(multiply(u, j), inverse(u)))):
        yield name + " alt", (g, inverse(g))*3
    yield "lower shear alt", (((1, 0), (1, 1)), ((1, 0), (-1, 1)))*3
    yield "cat, unbalanced", (cat,)*7
    yield "S3", (f, r, f, r, r, r, r)
    yield "SL2(Z)", (r, j, inverse(j), inverse(r), j, inverse(j))
    yield "dihedral order 8", (f, f, inverse(j), j)
    yield "dihedral order 8", (f, j, f, j, f, f)
    yield "double flip", (double(f, f),)*6
    yield "flip and identity", (double(f, identity(2)),)*6
    yield "degenerate", (double(d, identity(2)),)*6
    g = double(cat, r)
    yield "cat and order 3 alt", (g, inverse(g))*3
    b = double(f, j)
    yield "mixed blocks", (b, g, inverse(g), inverse(b), b, inverse(b))
    # Block anti-diagonal, with square neither I nor -I.
    a = ((0, 0, 1, 0), (0, 0, 0, 1), (2, 1, 0, 0), (1, 1, 0, 0))
    yield "block anti-diag alt", (a, inverse(a))*3


if __name__ == "__main__":
    print("Word                    h p  terms   limit polynomial")
    total = sum(check(label, word) for label, word in examples())
    print(f"PASS: {total} exact rank comparisons")
