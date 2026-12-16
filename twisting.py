"""Easy maps phi_pi and their twists, for pi in P_even(2s,2s), used here at s = 1:
the twisted crossing gives 2A^delta - A^t, which is multiplicative, with the same
d -> infinity law as the transposition.
Indices: upper row a_1..a_s c_1..c_s, lower row b_1..b_s d_1..d_s.
Signature: stable sort of the points (upper row left to right, then lower row
right to left) into blocks; sign of that permutation."""
import itertools
import numpy as np
from moments import wishart_moment, multiplicativity_defect, nc, all_e, estr


def perm_sign(seq):
    seq = list(seq)
    sgn = 1
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                sgn = -sgn
    return sgn


def signature(labels):
    """labels[k] = block label of point k, in linear order."""
    order = []
    firsts = []
    for x in labels:
        if x not in firsts:
            firsts.append(x)
    for f in firsts:
        order += [k for k in range(len(labels)) if labels[k] == f]
    return perm_sign(order)


def easy_choi(blocks, s, N, twisted):
    """blocks: list of lists of point names like 'a1','d2'."""
    n = N ** s
    L = np.zeros((n, n, n, n))
    names = [f'a{k}' for k in range(1, s + 1)] + [f'c{k}' for k in range(1, s + 1)] \
        + [f'b{k}' for k in range(1, s + 1)] + [f'd{k}' for k in range(1, s + 1)]
    linear = [f'a{k}' for k in range(1, s + 1)] + [f'c{k}' for k in range(1, s + 1)] \
        + [f'd{k}' for k in range(s, 0, -1)] + [f'b{k}' for k in range(s, 0, -1)]
    for vals in itertools.product(range(N), repeat=4 * s):
        v = dict(zip(names, vals))
        if any(len({v[x] for x in b}) > 1 for b in blocks):
            continue
        sgn = signature([v[x] for x in linear]) if twisted else 1
        idx = []
        for row in 'abcd':
            x = 0
            for k in range(1, s + 1):
                x = x * N + v[f'{row}{k}']
            idx.append(x)
        L[idx[0], idx[1], idx[2], idx[3]] = sgn
    return L


def compare(name, blocks, s, N, pmax=4, t=1.7):
    Lu = easy_choi(blocks, s, N, False)
    Lt = easy_choi(blocks, s, N, True)
    worst_law, worst_mult = 0, 0
    for p in range(1, pmax + 1):
        for e in all_e(p):
            mu = wishart_moment(Lu, t, e)
            mt = wishart_moment(Lt, t, e)
            worst_law = max(worst_law, abs(mu - mt))
            for part in nc(p):
                worst_mult = max(worst_mult, abs(multiplicativity_defect(Lt, e, part)))
    print(f'{name:32s} N={N}: max |untwisted - twisted| moment = {worst_law:.3e},'
          f' max twisted multiplicativity defect = {worst_mult:.3e}')


def tbar(blocks, k, l, N):
    """twisted easy map T_pi between tensor powers; points ('u',i), ('l',j);
    linear order: upper row left to right, then lower row right to left"""
    M = np.zeros((N ** l, N ** k))
    lin = [('u', i) for i in range(k)] + [('l', j) for j in reversed(range(l))]
    for iv in itertools.product(range(N), repeat=k):
        for jv in itertools.product(range(N), repeat=l):
            v = {('u', i): iv[i] for i in range(k)}
            v.update({('l', j): jv[j] for j in range(l)})
            if any(len({v[x] for x in b}) > 1 for b in blocks):
                continue
            col = sum(a * N**(k-1-i) for i,a in enumerate(iv))
            row = sum(a * N**(l-1-i) for i,a in enumerate(jv))
            M[row, col] += signature([v[x] for x in lin])
    return M


if __name__ == '__main__':
    N = 3
    L = easy_choi([['a1', 'd1'], ['c1', 'b1']], 1, N, True)
    A = np.arange(1, 10).reshape(3, 3).astype(float)
    print('twisted crossing is 2A^delta - A^t:', np.allclose(np.einsum('abcd,ac->bd', L, A), 2 * np.diag(np.diag(A)) - A.T))
    for N in (3, 4, 5):
        compare('crossing, s = 1', [['a1', 'd1'], ['c1', 'b1']], 1, N)
    cross = [[('u', 0), ('l', 1)], [('u', 1), ('l', 0)]]
    ident = [[('u', 0), ('l', 0)], [('u', 1), ('l', 1)]]
    J = tbar(cross + [[(x, i + 2) for (x, i) in b] for b in ident], 4, 4, 3)
    print('sign convention: juxtaposition = tensor product:', np.allclose(J, np.kron(tbar(cross, 2, 2, 3), tbar(ident, 2, 2, 3))))
