"""The map phi(A) = DA, with D = diag(1,w,...,w^{n-1}), w = e^{2 pi i/n}.
With d -> infinity, the *-moments of Wt/(dm) are compared with those of the law
(1 - m/n) delta_0 + (m/n) pi^n_{n/m}: they agree for e constant, and not in general."""
import numpy as np
from moments import choi_from_map, wishart_moment, free_bessel_moment, all_e, estr


def run(n, m):
    w = np.exp(2j * np.pi / n)
    D = np.diag([w ** a for a in range(n)])
    L = choi_from_map(lambda A: D @ A, n)
    t = m * n
    print(f'n = {n}, m = {m}')
    print(f'{"e":>6} {"limit":>12} {"Bessel":>12}')
    for p in range(1, 5):
        for e in all_e(p):
            true = wishart_moment(L, t, e) / m ** p
            bes = (m / n) * free_bessel_moment(n, n / m, e)
            flag = '' if abs(true - bes) < 1e-9 else '   <-- differs'
            print(f'{estr(e):>6} {true.real:12.6f} {bes:12.6f}{flag}')
    print()


if __name__ == '__main__':
    run(3, 3)
    run(4, 2)
