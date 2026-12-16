"""Exact Gaussian ascent bound and finite b boundary checks (standard library).
Run python3 boundary.py > boundary.log in the directory containing verify.py.
"""
from collections import Counter
from itertools import permutations, product
from random import Random
from verify import cycles, double, equations, identity, inverse, rank


def diagonal_rank(g):
    h = len(g)//2
    return sum(rank([{j: g[i][j] for j in block if g[i][j]}
                     for i in block]) for block in (range(h), range(h, 2*h)))


def check_word(word, letters=None):
    """Compare original integer equations against the sharp bound.
    If letters are given, compare each permutation at finite b against
    the noncrossing even-block formula, requiring cyclic alternation for J.
    """
    p = len(word)
    h = len(word[0])//2
    D = min([h] + [diagonal_rank(g) for g in word])
    count = 0
    coeff = Counter()
    for sigma in permutations(range(p)):
        if any(s == i for i, s in enumerate(sigma)):
            continue
        count += 1
        e = sum(s > i for i, s in enumerate(sigma))
        w = sum(s > i and sigma.index(i) > i for i, s in enumerate(sigma))
        nullity = 2*h*p - rank(equations(word, sigma))
        assert 2*nullity <= 2*h*(p+1-e) - D*(p-e-w)
        m = len(cycles(sigma))
        r = len(cycles([(sigma.index(i)+1)%p for i in range(p)]))
        assert e >= max(m, r-1)
        if letters is None:
            continue
        k = (p+1-m-r)//2
        survives = (p == 2*(k+m) and nullity == h*(p+2-r))
        expected = len(cycles([sigma[(i+1)%p] for i in range(p)])) == p+1-m
        for block in cycles(sigma):
            expected &= len(block) % 2 == 0
            expected &= all(letters[i] != letters[sigma[i]] for i in block)
        assert survives == expected
        if survives:
            coeff[k] += 1
    return count, sorted(coeff.items())


def integral_matrix(h, rng):
    n = 2*h
    g = [list(row) for row in identity(n)]
    for _ in range(2*h):
        i, j = rng.sample(range(n), 2)
        s = rng.choice((-2, -1, 1, 2))
        g[i] = [x+s*y for x, y in zip(g[i], g[j])]
    rng.shuffle(g)
    return tuple(map(tuple, g))


def check():
    f = ((0, 1), (1, 0))
    j = ((0, 1), (-1, 0))
    r = ((0, 1), (-1, -1))
    cat = ((2, 1), (1, 1))
    rng = Random(23)
    count = 0
    for p in (2, 4, 6, 8):
        for label, word, letters in (
                ('flip', (f,)*p, tuple(range(p))),
                ('rotation alt', (j, inverse(j))*(p//2), (1, -1)*(p//2)),
                ('rotation plain', (j,)*p, (1,)*p)):
            n, coeff = check_word(word, letters)
            count += n
            print(f'{label:15s} p={p}  (power of b, coefficient) {coeff}')
    for p in (3, 5, 6):
        for letters in product((1, -1), repeat=p):
            word = tuple(j if x == 1 else inverse(j) for x in letters)
            count += check_word(word, letters)[0]
    for h in (1, 2, 3):
        for _ in range(8):
            word = tuple(integral_matrix(h, rng) for _ in range(5))
            count += check_word(word)[0]
            g = word[0]
            test = (g, inverse(g))*2
            assert 8*h - rank(equations(test, (3, 0, 1, 2))) == 4*h-diagonal_rank(g)
    for gates in ((double(f,r), double(j, r)), (cat, f, r), (double(f, cat), double(j, r))):
        for _ in range(6):
            word = tuple(rng.choice(gates) for _ in range(6))
            count += check_word(word)[0]
    print('PASS:', count, 'centered terms and 24 fourth-moment identities')


if __name__ == '__main__':
    check()
