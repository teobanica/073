"""Easy maps phi_pi for pi in P_even(4,4), that is s = 2, indices a1 a2 c1 c2 (upper)
and b1 b2 d1 d2 (lower). For all symmetric pi with phi_pi and phi_pi* unital modulo
scalars, test the multiplicativity (M_sigma x M_gamma)(Lambda) = (M_sigma x M_sigma)(Lambda),
for sigma in NC(p), p <= 4. Also count the symmetric pi which are not multiplicative."""
import numpy as np
from moments import set_partitions, nc, perm_of, gen_moment
from twisting import easy_choi

PTS = ['a1', 'a2', 'c1', 'c2', 'b1', 'b2', 'd1', 'd2']
MID = {'a1': 'c1', 'a2': 'c2', 'c1': 'a1', 'c2': 'a2', 'b1': 'd1', 'b2': 'd2', 'd1': 'b1', 'd2': 'b2'}
UPDOWN = {'a1': 'b1', 'a2': 'b2', 'c1': 'd1', 'c2': 'd2', 'b1': 'a1', 'b2': 'a2', 'd1': 'c1', 'd2': 'c2'}


def canon(blocks):
    return tuple(sorted(tuple(sorted(b)) for b in blocks))


def unital(L):
    n = L.shape[0]
    D = np.einsum('abad->bd', L)          # phi(1)
    return np.allclose(D, D[0, 0] * np.eye(n))


def mult_defect(L, pmax=4):
    worst = 0
    for p in range(1, pmax + 1):
        e = (1,) * p
        gam = [(r + 1) % p for r in range(p)]
        for part in nc(p):
            s = perm_of(part, p)
            worst = max(worst, abs(gen_moment(L, s, gam, e) - gen_moment(L, s, s, e)))
    return worst


if __name__ == '__main__':
    parts = [[[PTS[i] for i in b] for b in q] for q in set_partitions(8) if all(len(b) % 2 == 0 for b in q)]
    sym = [q for q in parts if canon(q) == canon([[MID[x] for x in b] for b in q])]
    print('even partitions of 8 points:', len(parts), ' symmetric:', len(sym))
    good, bad, nonunital_bad = 0, [], 0
    for q in sym:
        L = easy_choi(q, 2, 3, False)
        Ls = easy_choi([[UPDOWN[x] for x in b] for b in q], 2, 3, False)
        u = unital(L) and unital(Ls)
        dft = mult_defect(L)
        if u:
            if dft < 1e-12:
                good += 1
            else:
                bad.append((q, dft))
        elif dft > 1e-12:
            nonunital_bad += 1
    print('symmetric, phi and phi* unital modulo scalars:', good + len(bad),
          ' multiplicative:', good, ' not multiplicative:', len(bad))
    for q, d in bad[:5]:
        print('   ', q, d)
    print('symmetric but not unital, and not multiplicative:', nonunital_bad)
