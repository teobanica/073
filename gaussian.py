"""Gaussian regime: the *-moments of (id x phi)(G), G an n x n matrix with a free semicircular diagonal
and free circular upper entries, are sum_{pi in NC_2(p)} (M_pi x M_gamma)(Lambda^e). For linear transpositions at h = 1
and N large these should approach semicircular moments (theta^2 = 1) or circular moments, and
for 2 maps a free family."""
import itertools
import numpy as np
from moments import nc, perm_of, adjoint, all_e, estr
from families import choi_theta, TH, gen_joint, inv2


def pairings(p):
    return [q for q in nc(p) if all(len(b) == 2 for b in q)]


def gauss_joint(Ls, e):
    p = len(e)
    gam = [(r + 1) % p for r in range(p)]
    Lr = [Ls[r] if e[r] == 1 else adjoint(Ls[r]) for r in range(p)]
    return sum(gen_joint(Lr, perm_of(q, p), gam).real for q in pairings(p))


def free_prediction(mats, e):
    """number of noncrossing pairings all of whose pairs have word 1"""
    p = len(e)
    cnt = 0
    for q in pairings(p):
        ok = True
        for (r1, r2) in q:
            A = mats[r1] if e[r1] == 1 else inv2(mats[r1])
            B = mats[r2] if e[r2] == 1 else inv2(mats[r2])
            if not np.array_equal(A @ B, np.eye(2, dtype=int)):
                ok = False
        cnt += ok
    return cnt


if __name__ == '__main__':
    for names in (('trans',), ('ord3',), ('cat',), ('trans', 'ord3'), ('ord3', 'ord4')):
        for N in (7, 11):
            Ls = {x: choi_theta(TH[x], N) for x in names}
            worst = 0
            for p in (2, 4):
                for labels in itertools.product(names, repeat=p):
                    for e in all_e(p):
                        val = gauss_joint([Ls[x] for x in labels], e)
                        pred = free_prediction([TH[x] for x in labels], e)
                        worst = max(worst, abs(val - pred))
            print(f'{"+".join(names):11s} N={N:2d}: max deviation from the free (semi)circular prediction, p = 2, 4: {worst:.4f}')
