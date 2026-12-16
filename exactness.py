"""Exactness in the counting theorem (Theorem 4.4), as a complement to verify.py:
for words g_1..g_p in GL_2h(Z) and all sigma in S_p, compare
  delta = h(p+2-|pi|) - dim V_Q,   pi = gamma sigma^{-1},
with the combinatorial admissibility test, and check that in the admissible case all the
nonzero Smith invariants of the integer system are 1 (exactness at every modulus)."""
import itertools, random
import numpy as np

PR = 1000003


def rank_mod(M, p=PR):
    M = [[x % p for x in row] for row in M]
    rows, cols, r = len(M), len(M[0]) if M else 0, 0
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


def smith_invariants(M):
    """nonzero Smith invariants of an integer matrix (list of lists)"""
    A = [row[:] for row in M]
    m, n = len(A), len(A[0])
    inv = []
    t = 0
    while t < min(m, n):
        # find nonzero entry with smallest abs value in submatrix
        best = None
        for i in range(t, m):
            for j in range(t, n):
                if A[i][j] and (best is None or abs(A[i][j]) < abs(A[best[0]][best[1]])):
                    best = (i, j)
        if best is None:
            break
        i, j = best
        A[t], A[i] = A[i], A[t]
        for row in A:
            row[t], row[j] = row[j], row[t]
        while True:
            done = True
            for i in range(t + 1, m):
                if A[i][t]:
                    q = A[i][t] // A[t][t]
                    A[i] = [a - q * b for a, b in zip(A[i], A[t])]
                    if A[i][t]:
                        done = False
            for j in range(t + 1, n):
                if A[t][j]:
                    q = A[t][j] // A[t][t]
                    for row in A:
                        row[j] -= q * row[t]
                    if A[t][j]:
                        done = False
            if done:
                # divisibility condition
                bad = next(((i, j) for i in range(t + 1, m) for j in range(t + 1, n) if A[i][j] % A[t][t]), None)
                if bad is None:
                    break
                A[t] = [a + b for a, b in zip(A[t], A[bad[0]])]
                continue
            # move smallest to pivot
            best = None
            for i in range(t, m):
                if A[i][t] and (best is None or abs(A[i][t]) < abs(A[best][t])):
                    best = i
            bestc = None
            for j in range(t, n):
                if A[t][j] and (bestc is None or abs(A[t][j]) < abs(A[t][bestc])):
                    bestc = j
            if abs(A[best][t]) <= abs(A[t][bestc]):
                A[t], A[best] = A[best], A[t]
            else:
                for row in A:
                    row[t], row[bestc] = row[bestc], row[t]
        inv.append(abs(A[t][t]))
        t += 1
    return inv


def cycles(perm):
    seen, out = set(), []
    for x in range(len(perm)):
        if x not in seen:
            c = []
            while x not in seen:
                seen.add(x); c.append(x); x = perm[x]
            out.append(c)
    return out


def blocks_cross(D, E):
    for a, c in itertools.combinations(sorted(D), 2):
        for b, d in itertools.combinations(sorted(E), 2):
            if a < b < c < d or b < a < d < c:
                return True
    return False


def is_H(M, h):
    I = np.eye(h, dtype=object)
    return np.array_equal(M[:h, :h], I) and not M[:h, h:].any() and not M[h:, :h].any()


def is_anti(M, h):
    return not M[:h, :h].any() and not M[h:, h:].any()


def inv_int(M):
    Mi = np.round(np.linalg.inv(M.astype(float))).astype(int).astype(object)
    assert np.array_equal(M.dot(Mi), np.eye(len(M), dtype=object))
    return Mi


def admissible(word, sigma, h):
    p = len(word)
    dim = 2 * h
    A = [np.eye(dim, dtype=object)]
    for g in word:
        A.append(A[-1].dot(g))
    if not np.array_equal(A[p], np.eye(dim, dtype=object)):
        return False
    sinv = [0] * p
    for i, x in enumerate(sigma):
        sinv[x] = i
    pi = [(sinv[x] + 1) % p for x in range(p)]
    cyc = cycles(pi)
    for c in cyc:
        s = sorted(c)
        for k, x in enumerate(s):
            if pi[x] != s[(k + 1) % len(s)]:
                return False
        for x in c:
            if not is_H(inv_int(A[c[0]]).dot(A[x]), h):
                return False
    for D, E in itertools.combinations(cyc, 2):
        if blocks_cross(D, E):
            flags = {is_anti(inv_int(A[x]).dot(A[y]), h) for x in D for y in E}
            assert len(flags) == 1, 'representative dependence'
            if not flags.pop():
                return False
    return True


def system(word, sigma, h):
    p = len(word)
    rows = []
    for r in range(p):
        g = word[r]
        for comp in range(2 * h):
            row = [0] * (2 * h * p)
            if comp < h:
                row[h * r + comp] += 1
            else:
                row[h * p + h * r + comp - h] += 1
            for k in range(h):
                row[h * sigma[r] + k] -= int(g[comp, k])
                row[h * p + h * ((r + 1) % p) + k] -= int(g[comp, h + k])
            rows.append(row)
    return rows


def run(name, gens, h, pmax=4, sample=25, seed=0):
    rnd = random.Random(seed)
    letters = gens + [inv_int(g) for g in gens]
    mism, total, adm, inexact = 0, 0, 0, 0
    for p in range(1, pmax + 3):
        if p <= pmax:
            words = list(itertools.product(range(len(letters)), repeat=p))
        else:
            words = [tuple(rnd.randrange(len(letters)) for _ in range(p)) for _ in range(sample)]
        for wi in words:
            word = [letters[i] for i in wi]
            for sigma in itertools.permutations(range(p)):
                sinv = [0] * p
                for i, x in enumerate(sigma):
                    sinv[x] = i
                pi = [(sinv[x] + 1) % p for x in range(p)]
                S = system(word, list(sigma), h)
                dimV = 2 * h * p - rank_mod(S)
                delta = h * (p + 2 - len(cycles(pi))) - dimV
                a = admissible(word, list(sigma), h)
                total += 1
                if delta < 0 or (delta == 0) != a:
                    mism += 1
                if a:
                    adm += 1
                    if any(s != 1 for s in smith_invariants(S)):
                        inexact += 1
    print(f'{name:28s} h={h}: {total:7d} comparisons, {adm:5d} admissible, mismatches {mism}, admissible but inexact {inexact}')
    return total, mism


def M(rows):
    return np.array(rows, dtype=object)


if __name__ == '__main__':
    F, J = M([[0, 1], [1, 0]]), M([[0, 1], [-1, 0]])
    T3, C = M([[0, 1], [-1, -1]]), M([[2, 1], [1, 1]])
    shear, D = M([[1, 1], [0, 1]]), M([[1, 0], [0, -1]])
    cJ = M([[-1, 2], [-1, 1]])
    res = [run('F', [F], 1), run('J', [J], 1), run('conjugated J', [cJ], 1), run('cat', [C], 1),
           run('shear', [shear], 1), run('diag(1,-1)', [D], 1),
           run('F, T3', [F, T3], 1, pmax=3), run('T3, J', [T3, J], 1, pmax=3), run('F, J', [F, J], 1, pmax=3)]
    I2, Z2 = np.eye(2, dtype=int), np.zeros((2, 2), dtype=int)
    g1 = M(np.block([[Z2, I2], [np.array([[2, 1], [1, 1]]), Z2]]).tolist())
    g2 = M(np.block([[np.diag([2, 0]), I2], [I2, Z2]]).tolist())
    g3 = M(np.block([[I2, Z2], [Z2, np.array([[0, 1], [1, 0]])]]).tolist())
    g4 = M(np.block([[I2, np.array([[1, 0], [0, 0]])], [Z2, I2]]).tolist())
    res += [run('(0 I; C 0)', [g1], 2, pmax=3, sample=15),
            run('(P I; I 0), P=diag(2,0)', [g2], 2, pmax=3, sample=15),
            run('diag(I, flip) in H', [g3], 2, pmax=3, sample=15),
            run('rank one shear', [g4], 2, pmax=3, sample=15),
            run('(0 I; C 0) and rank one shear', [g1, g4], 2, pmax=2, sample=15)]
    print(f'total: {len(res)} families, {sum(r[0] for r in res)} comparisons, {sum(r[1] for r in res)} mismatches')
