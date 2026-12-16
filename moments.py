"""Generalized *-moments of Choi matrices, and the d -> infinity *-moments
of block-modified Wishart matrices.

Lam is stored as a 4-index array L[a,b,c,d] = Lambda_{ab,cd} = phi(e_ac)_bd.
The generalized moment (M_sigma^e x M_tau^e)(Lambda) is
  n^{-|sigma|-|tau|} sum_{i,j} prod_r Lambda^{e_r}_{i_r j_r, i_sigma(r) j_tau(r)}
and the d -> infinity *-moment of Wt/d (Wt = (id x phi)W, W = YY^*) is
  sum_{sigma in NC(p)} (mn)^{|sigma|} (M_sigma^e x M_gamma^e)(Lambda).
"""
import itertools
import numpy as np

LETTERS = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'


def adjoint(L):
    # Lambda^*_{ab,cd} = conj(Lambda_{cd,ab})
    return np.conj(L.transpose(2, 3, 0, 1))


def set_partitions(p):
    if p == 0:
        yield []
        return
    for part in set_partitions(p - 1):
        for k in range(len(part)):
            yield part[:k] + [part[k] + [p - 1]] + part[k + 1:]
        yield part + [[p - 1]]


def is_noncrossing(part):
    for b1, b2 in itertools.combinations(part, 2):
        for a, c in itertools.combinations(sorted(b1), 2):
            for b, d in itertools.combinations(sorted(b2), 2):
                if a < b < c < d or b < a < d < c:
                    return False
    return True


def nc(p):
    return [sorted(sorted(b) for b in q) for q in set_partitions(p) if is_noncrossing(q)]


def perm_of(part, p):
    s = list(range(p))
    for b in part:
        for k in range(len(b)):
            s[b[k]] = b[(k + 1) % len(b)]
    return s


def ncycles(s):
    seen, c = set(), 0
    for x in range(len(s)):
        if x not in seen:
            c += 1
            while x not in seen:
                seen.add(x)
                x = s[x]
    return c


def gen_moment(L, sigma, tau, e):
    n = L.shape[0]
    p = len(e)
    Ls = adjoint(L)
    ops, subs = [], []
    for r in range(p):
        ops.append(L if e[r] == 1 else Ls)
        subs.append(LETTERS[r] + LETTERS[p + r] + LETTERS[sigma[r]] + LETTERS[p + tau[r]])
    val = np.einsum(','.join(subs) + '->', *ops, optimize='greedy')
    return val / n ** (ncycles(sigma) + ncycles(tau))


def wishart_moment(L, t, e):
    """d -> infinity limit of E tr((Wt/d)^{e_1}...(Wt/d)^{e_p}), with t = mn."""
    p = len(e)
    gamma = [(r + 1) % p for r in range(p)]
    tot = 0
    for part in nc(p):
        s = perm_of(part, p)
        tot += t ** len(part) * gen_moment(L, s, gamma, e)
    return tot


def multiplicativity_defect(L, e, part):
    p = len(e)
    s = perm_of(part, p)
    gamma = [(r + 1) % p for r in range(p)]
    return gen_moment(L, s, gamma, e) - gen_moment(L, s, s, e)


def free_bessel_moment(s, t, e):
    """*-moment of pi^s_t, s = 0 meaning s = infinity."""
    tot = 0
    for part in nc(len(e)):
        ok = True
        for b in part:
            ch = sum(1 if e[r] == 1 else -1 for r in b)
            if (s == 0 and ch != 0) or (s > 0 and ch % s != 0):
                ok = False
        if ok:
            tot += t ** len(part)
    return tot


def all_e(p):
    return [tuple(x) for x in itertools.product([1, 2], repeat=p)]  # 2 means *


def estr(e):
    return ''.join('1' if x == 1 else '*' for x in e)


def choi_from_map(phi, n):
    """Lambda_{ab,cd} = phi(e_ac)_bd for a linear map phi on n x n matrices."""
    L = np.zeros((n, n, n, n), dtype=complex)
    for a in range(n):
        for c in range(n):
            E = np.zeros((n, n), dtype=complex)
            E[a, c] = 1
            L[a, :, c, :] = phi(E)
    return L
