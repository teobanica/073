"""Spectral pieces: Lambda = sum_k w^k P_k with P_k the spectral projections of U_theta.
Joint multiplicativity on {P_k} means the pieces (Pi_t x id)(P_k) behave like Pi_t(P_k):
free, free Poisson of parameter t tr(P_k)."""
import itertools, numpy as np
from moments import nc, perm_of, gen_moment, LETTERS, ncycles
from families import choi_theta, TH, gen_joint
def pieces(th, N, s):
    U = choi_theta(th, N).reshape(N*N, N*N)
    w = np.exp(2j*np.pi/s)
    Ps = []
    for k in range(s):
        P = sum(w**(-j*k) * np.linalg.matrix_power(U, j) for j in range(s)) / s
        Ps.append(P.reshape(N, N, N, N))
    return Ps
def joint_defect(Ps, pmax=4):
    worst = 0
    for p in range(1, pmax+1):
        gam = [(r+1) % p for r in range(p)]
        for lab in itertools.product(range(len(Ps)), repeat=p):
            Ls = [Ps[j] for j in lab]
            for part in nc(p):
                s = perm_of(part, p)
                worst = max(worst, abs(gen_joint(Ls, s, gam) - gen_joint(Ls, s, s)))
    return worst
for N in (3, 5):
    print('transposition, n =', N, ' joint defect on {P_+, P_-}:', f'{joint_defect(pieces(TH["trans"], N, 2)):.2e}')
for N in (5, 7, 11):
    print('order 3 map,   N =', N, ' joint defect on {P_0,P_1,P_2}:', f'{joint_defect(pieces(TH["ord3"], N, 3), 3):.2e}', ' 1/N =', f'{1/N:.2e}')
