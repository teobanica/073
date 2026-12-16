"""Joint regime (Fukuda-Sniady regime 2): d and N = n grow together, environment
dm = l fixed. For a linear transposition theta at h = 1 the d-exponent plus the
N-exponent of the term of sigma in S_p is
   E(sigma, e) = |sigma^-1 gamma| - p - 2 + dim V(sigma, e),
with V(sigma,e) = {(i,j) : (i_r, j_r) = theta_r(i_sigma(r), j_r+1)} over F_N, N a large prime.
We list max E and the number of maximizers, grouped by |sigma| (the power of l).
Only exponent 0 counts in the limit. Use verify.py for exact rational ranks."""
import itertools
from collections import Counter
import numpy as np

P = 1000003


def rank_mod(M, p=P):
    M = [list(map(lambda x: x % p, row)) for row in M]
    rows, cols = len(M), len(M[0])
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if M[i][c]), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        inv = pow(M[r][c], p - 2, p)
        M[r] = [x * inv % p for x in M[r]]
        for i in range(rows):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [(a - f * b) % p for a, b in zip(M[i], M[r])]
        r += 1
    return r


def ncyc(s):
    seen, c = set(), 0
    for x in range(len(s)):
        if x not in seen:
            c += 1
            while x not in seen:
                seen.add(x)
                x = s[x]
    return c


def dimV(sigma, mats):
    p = len(sigma)
    rows = []
    # unknowns: i_0..i_{p-1}, j_0..j_{p-1}
    for r in range(p):
        th = mats[r]
        for comp in range(2):
            row = [0] * (2 * p)
            row[(0 if comp == 0 else p) + r] += 1            # v_r component
            row[sigma[r]] -= th[comp][0]                      # i_sigma(r)
            row[p + (r + 1) % p] -= th[comp][1]               # j_{r+1}
            rows.append(row)
    return 2 * p - rank_mod(rows)


def analyze(name, th, thinv, p, e):
    gamma = [(r + 1) % p for r in range(p)]
    mats = [th if x == 1 else thinv for x in e]
    best, cnt = None, Counter()
    for sigma in itertools.permutations(range(p)):
        sinv = [0] * p
        for i, x in enumerate(sigma):
            sinv[x] = i
        sg = [sinv[gamma[i]] for i in range(p)]
        E = ncyc(sg) - p - 2 + dimV(sigma, mats)
        if best is None or E > best:
            best, cnt = E, Counter()
        if E == best:
            cnt[ncyc(sigma)] += 1
    poly = ' + '.join(f'{cnt[k]} l^{k}' for k in sorted(cnt))
    if best < 0:
        poly += ' (limit 0)'
    print(f'{name:6s} p={p} e={"".join("1" if x == 1 else "*" for x in e)}: max E = {best:3d}, maximizers by |sigma|: {poly}')


if __name__ == '__main__':
    T = [[0, 1], [1, 0]]
    O3, O3i = [[0, 1], [-1, -1]], [[-1, -1], [1, 0]]
    for p in (2, 4, 6, 8):
        analyze('trans', T, T, p, (1,) * p)
    for p in (2, 3, 4, 5, 6):
        analyze('ord3', O3, O3i, p, (1,) * p)
    for p in (2, 4, 6):
        analyze('ord3', O3, O3i, p, (1, 2) * (p // 2))
    O4, O4i = [[0, 1], [-1, 0]], [[0, -1], [1, 0]]
    O6, O6i = [[0, 1], [-1, 1]], [[1, -1], [1, 0]]
    CAT, CATi = [[2, 1], [1, 1]], [[1, -1], [-1, 2]]
    for name, a, b in (('ord4', O4, O4i), ('ord6', O6, O6i), ('cat', CAT, CATi)):
        for p in (2, 4, 6):
            analyze(name, a, b, p, (1, 2) * (p // 2))
    analyze('ord4', O4, O4i, 8, (1,) * 8)
    analyze('ord3', O3, O3i, 6, (1, 1, 2, 2, 1, 2))
