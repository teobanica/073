"""Square case n = d of the joint limit (Theorem 12.3): for words in integral linear transpositions,
compare the sum over admissible permutations of M^{|pi^{-1} gamma|} (Theorem 5.1 at c = 1) with the
moments of the characters x_g = sum_i chi_i lambda_g chi_i of the crossed product of the graph product
of free orthogonal quantum groups, computed by the Wick formula for mixtures of free and classical
semicircular variables. Both sides are printed as {power of M: coefficient}."""

import itertools
from collections import Counter
import numpy as np
from exactness import admissible, cycles, inv_int, M as mat

def is_H(X, h):
    return np.array_equal(X[:h, :h], np.eye(h, dtype=object)) and not X[:h, h:].any() and not X[h:, :h].any()
def is_anti(X, h):
    return not X[:h, :h].any() and not X[h:, h:].any()

def wishart_poly(word, h):
    p = len(word); out = Counter()
    for s in itertools.permutations(range(p)):
        if admissible(word, list(s), h):
            out[len(cycles(list(s)))] += 1
    return dict(out)

def pairings(pts):
    if not pts:
        yield []
        return
    a = pts[0]
    for k in range(1, len(pts)):
        b = pts[k]
        rest = pts[1:k] + pts[k+1:]
        for q in pairings(rest):
            yield [(a, b)] + q

def char_poly(word, h):
    p = len(word); dim = 2 * h
    A = [np.eye(dim, dtype=object)]
    for g in word:
        A.append(A[-1].dot(g))
    if not np.array_equal(A[p], np.eye(dim, dtype=object)):
        return {}
    # position 2r (0-based 2r) : vertex A_r, index i_r ; position 2r+1: vertex A_{r+1}, index i_r
    vert = []
    for r in range(p):
        vert += [A[r], A[r + 1]]
    idx = [r for r in range(p) for _ in (0, 1)]
    Ainv = [inv_int(X) for X in vert]
    out = Counter()
    for q in pairings(list(range(2 * p))):
        ok = all(is_H(Ainv[x].dot(vert[y]), h) for x, y in q)
        if not ok:
            continue
        for (a, b), (c, d) in itertools.combinations(q, 2):
            a, b = sorted((a, b)); c, d = sorted((c, d))
            if a < c < b < d or c < a < d < b:
                if not is_anti(Ainv[a].dot(vert[c]), h):
                    ok = False
                    break
        if not ok:
            continue
        parent = list(range(p))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for x, y in q:
            parent[find(idx[x])] = find(idx[y])
        out[len({find(r) for r in range(p)})] += 1
    return dict(out)

F, J = mat([[0,1],[1,0]]), mat([[0,1],[-1,0]])
C, T3, sh = mat([[2,1],[1,1]]), mat([[0,1],[-1,-1]]), mat([[1,1],[0,1]])
D = mat([[1,0],[0,-1]])
I2, Z2 = np.eye(2, dtype=int), np.zeros((2,2), dtype=int)
g1 = mat(np.block([[Z2, I2], [np.array([[2,1],[1,1]]), Z2]]).tolist())
Ci, shi, T3i, Ji, g1i = inv_int(C), inv_int(sh), inv_int(T3), inv_int(J), inv_int(g1)
def w(g, sg):
    return [g if s == '+' else inv_int(g) for s in sg]
tests = [('F ++++', w(F, '++++'), 1), ('F +^6', w(F, '++++++'), 1), ('J (+-)^3', w(J, '+-+-+-'), 1),
         ('J +^8', w(J, '++++++++'), 1), ('cat (+-)^3', w(C, '+-+-+-'), 1), ('T3 ++--+-', w(T3, '++--+-'), 1),
         ('F C F C^-1', [F, C, F, Ci], 1), ('F C F C^-1 F F', [F, C, F, Ci, F, F], 1),
         ('F C F F C^-1 F', [F, C, F, F, Ci, F], 1), ('diag(1,-1)^4', [D]*4, 1), ('D F F D D D', [D, F, F, D, D, D], 1),
         ('D F D F', [D, F, D, F], 1), ('F J F J', [F, J, F, J], 1), ('F J J F', [F, J, J, F], 1),
         ('F J F J J J', [F, J, F, J, J, J], 1), ('shear F F shear^-1', [sh, F, F, shi], 1),
         ('F shear F F shear^-1 F', [F, sh, F, F, shi, F], 1), ('shear F shear^-1 F', [sh, F, shi, F], 1),
         ('T3 F T3 F', [T3, F, T3, F], 1), ('J T3^-1 J^-1 T3', [J, T3i, Ji, T3], 1),
         ('(0 I;C 0) +-+-', w(g1, '+-+-'), 2), ('(0 I;C 0) ++--', w(g1, '++--'), 2)]
bad = 0
for name, word, h in tests:
    a, b = wishart_poly(word, h), char_poly(word, h)
    bad += a != b
    print(f'{name:24s} Wishart {dict(sorted(a.items()))}   characters {dict(sorted(b.items()))}')
print(f'{len(tests)} words, {bad} differences')
