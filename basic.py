"""The basic multiplicative maps, with random complex matrices B and random unitaries U:
in *-moments, Tr(BA)1, UAU^*, UA^tU^*, A^delta and 2A^delta - A^t are multiplicative, while
BAC and BA^tC with BC = 1 and B not unitary are multiplicative in moments only."""
import numpy as np
from moments import choi_from_map, nc, perm_of, gen_moment, all_e

rng = np.random.default_rng(1)


def defect(L, pmax=4):
    worst = 0
    for p in range(1, pmax + 1):
        gam = [(r + 1) % p for r in range(p)]
        for e in all_e(p):
            for part in nc(p):
                s = perm_of(part, p)
                worst = max(worst, abs(gen_moment(L, s, gam, e) - gen_moment(L, s, s, e)))
    return worst


def defect_moments(L, pmax=4):
    worst = 0
    for p in range(1, pmax + 1):
        gam = [(r + 1) % p for r in range(p)]
        e = (1,) * p
        for part in nc(p):
            s = perm_of(part, p)
            worst = max(worst, abs(gen_moment(L, s, gam, e) - gen_moment(L, s, s, e)))
    return worst


if __name__ == '__main__':
    n = 3
    B = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    Bi = np.linalg.inv(B)
    U, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    maps = {
        'Tr(BA)1': lambda A: np.trace(B @ A) * np.eye(n),
        'UAU*': lambda A: U @ A @ U.conj().T,
        'UA^tU*': lambda A: U @ A.T @ U.conj().T,
        'A^delta': lambda A: np.diag(np.diag(A)),
        '2A^delta-A^t': lambda A: 2 * np.diag(np.diag(A)) - A.T,
        'BAB^-1': lambda A: B @ A @ Bi,
        'BA^tB^-1': lambda A: B @ A.T @ Bi,
    }
    for name, f in maps.items():
        L = choi_from_map(f, n)
        print(f'{name:14s} max defect, p <= 4: in moments {defect_moments(L):.2e}, in *-moments {defect(L):.2e}')
