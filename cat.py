"""Finite tests of the cat calculations. Python 3 and NumPy.

Compute the period from C mod N, check the exact partial-transpose row
and column degrees, and compare the Fibonacci and Fourier calculations.
For the arc [0,1/3) (angles in turns), construct the spectral projection
directly, including endpoint conventions. Print its partial trace error,
the partial transpose norm and the Fourier upper bound. These small N
examples illustrate the proof, and are not estimates of asymptotic errors.
"""
from math import gcd, sqrt
from random import Random
import numpy as np


def action(n):
    x, y = np.indices((n, n))
    return (((2*x + y) % n)*n + (x+y) % n).ravel()


def cycles(perm):
    seen = set()
    for start in range(len(perm)):
        if start not in seen:
            orbit = []
            j = start
            while j not in seen:
                orbit.append(j)
                seen.add(j)
                j = int(perm[j])
            yield orbit


def arc(n):
    eye = np.arange(n*n)
    perm = action(n)
    state = eye.copy()
    moves = []
    norms = []
    a, b = 0, 1
    while True:
        moves.append(state.copy())
        # Partial transpose of each 1 at (row, column).
        rows = (state//n)*n + eye % n
        cols = (eye//n)*n + state % n
        rd, cd = np.bincount(rows), np.bincount(cols)
        pr = gcd(n, b)
        pt = gcd(n, b-a)
        assert np.all(rd[rd > 0] == pr) and np.all(cd[cd > 0] == pt)
        assert pr*pt == gcd(n, b*(b-a))
        norms.append(sqrt(pr*pt))
        a, b = (a+b) % n, (a+2*b) % n
        state = perm[state]
        if np.array_equal(state, eye):
            break
    q = len(moves)
    coeff = np.fft.fft((3*np.arange(q) < q).astype(float))/q
    proj = np.zeros((n*n, n*n), complex)
    for z, move in zip(coeff, moves):
        proj[move, eye] += z
    assert np.allclose(proj, proj.conj().T)
    assert np.allclose(proj@proj, proj)
    # Check spectral calculus independently on each permutation cycle.
    for orbit in cycles(perm):
        k = len(orbit)
        vecs = np.fft.fft(np.eye(k), axis=0)/sqrt(k)
        keep = vecs[:, 3*np.arange(k) < k]
        assert np.allclose(proj[np.ix_(orbit, orbit)], keep@keep.conj().T)
    P = proj.reshape(n,n,n,n)
    E = np.einsum('abac->bc', P)/n
    pt = P.transpose(0,3,2,1).reshape(n*n,n*n)
    actual = np.linalg.norm(pt, 2)
    bound = abs(coeff)@np.array(norms)
    assert actual <= bound + 1e-10
    print(f'{n:4} {q:5} {np.trace(E).real/n:10.6f} '
          f'{np.linalg.norm(E-np.eye(n)/3)/sqrt(n):12.6f} '
          f'{actual/sqrt(n):12.6f} {bound/sqrt(n):12.6f}')


def mark(n, l, rng):
    """Finite version of the marking construction with an illustrative cutoff."""
    perm = action(n)
    parts = list(cycles(perm))
    L = int(sqrt(n))
    while sum(len(o) for o in parts if len(o) < L) > n*n/sqrt(n):
        L -= 1
    groups = []
    for orbit in parts:
        size = len(orbit)
        if size < L:
            continue
        for start in range(0, (size//L)*L, L):
            stop = start+L if start+2*L <= size else size
            for i in range(start+rng.randrange(l), stop-l+1, l):
                groups.append(orbit[i:i+l])
    v = np.asarray(groups, dtype=int).reshape(-1,l)
    assert v.size > 0 and np.unique(v).size == v.size
    assert np.array_equal(perm[v[:,:-1]], v[:,1:])
    errors = []
    for j in range(l):
        x = np.bincount(v[:,j] % n, minlength=n)/n
        errors.append(np.linalg.norm(x-1/l)/sqrt(n))
    print(f'{n:4} {L:4} {v.size/n**2:10.6f} {max(errors):12.6f}')


if __name__ == '__main__':
    print("Arc [0,1/3) in turns")
    print("   N     q      trace   L2(E-I/3)  norm/sqrt N bound/sqrt N")
    for n in (2,3,4,5,6,7,8,9,10,11,12,15,16,19,20):
        arc(n)
    rng = Random(42)
    print("Three positions on marked orbits")
    print("   N    L  retained    max L2(E-I/3)")
    for n in (31, 57, 91, 131, 197, 257, 389, 521):
        mark(n, 3, rng)
    print('PASS: Fourier projections, row and column counts, orbit markings')
