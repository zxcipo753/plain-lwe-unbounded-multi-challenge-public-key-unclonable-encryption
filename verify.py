#!/usr/bin/env python3
"""Finite checks for public-key unclonable encryption.

All four suites use the standard library. Calculations use integers,
Gaussian integers and rational numbers, apart from a trigonometric
consistency check. Random examples have fixed seeds. The security
reductions, asymptotic bounds and general operator estimates are analytic.
"""

from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache, reduce
from itertools import permutations, product
from math import asin, comb, gcd, isqrt, sin, sqrt
from operator import xor
from random import Random

if not __debug__:
    raise SystemExit("Run without -O so every assertion is checked.")


def lcm(*integers):
    """Least common multiple of positive denominators, also on Python 3.8."""
    value = 1
    for n in integers:
        value = value // gcd(value, n) * n
    return value


# Fresh batches under a fixed public key

def weight(x):
    return bin(x).count("1")


def dotbit(a, b):
    return weight(a & b) % 2


def bits(x, n):
    return tuple((x >> i) & 1 for i in range(n))


def pack(v):
    return sum(a << i for i, a in enumerate(v))


def hankel(seed, rows, cols, x):
    assert 0 <= x < 1 << cols and 0 <= seed < 1 << (rows + cols - 1)
    return pack(dotbit(x, seed >> i) for i in range(rows))


def phase(seed, y, n):
    return sum(((seed >> (i + j)) & 1) * ((y >> i) & 1) * ((y >> j) & 1)
               for i in range(n) for j in range(n)) % 4


def blocks():
    # Compute d rho^T directly from the private Walsh columns, in units of i^j.
    # Accumulate signed integer real and imaginary counts separately.
    for n in range(2, 7):
        for m in range(1, n):
            for x in range(1, 1 << m):
                law = Counter(hankel(a, n - m, m, x) for a in range(1 << (n - 1)))
                assert law == Counter({y: 1 << (m - 1) for y in range(1 << (n - m))})
        for x in range(1, 1 << n):
            law = Counter(hankel(a, n, n, x) for a in range(1 << (2 * n - 1)))
            assert law == Counter({y: 1 << (n - 1) for y in range(1 << n)})
    for n, m in ((2, 1), (3, 1), (3, 2)):
        s, d, R = n - m, 1 << n, 1 << m
        mask = R - 1
        phases = [[phase(h, x, n) for x in range(d)] for h in range(1 << (2 * n - 1))]
        for h, f in enumerate(phases):
            for x, y in product(range(d), repeat=2):
                assert (f[x ^ y] - f[x] - f[y]) % 4 == 2 * dotbit(x, hankel(h, n, n, y))
        for z in range(R):
            mean = [[0, 0] for _ in range(d*d)]
            cov = [[0, 0] for _ in range(d**4)]
            count = 0
            for w, a, f in product(range(R), range(1 << (n-1)), phases):
                count += 1
                cols = [(z ^ w ^ hankel(a, m, s, t)) | (t << m) for t in range(1 << s)]
                # Decode via the rows of [I | A^T], independently of hankel().
                checks = [(1 << i) | sum(((a >> (i+j)) & 1) << (m+j)
                                         for j in range(s)) for i in range(m)]
                assert Counter((col >> m, pack(dotbit(row, col) for row in checks))
                               for col in cols) == {(t, z ^ w): 1 for t in range(1 << s)}
                entries = []
                for y, yp in product(range(d), repeat=2):
                    j = y ^ yp
                    u, v = j & mask, j >> m
                    raw = sum((-1)**dotbit(col, j) for col in cols)
                    assert raw == (1 << s) * (-1)**dotbit(z ^ w, u) * (hankel(a, s, m, u) == v)
                    if j and raw:
                        e = y*d + yp
                        p = (f[yp] - f[y] + 2*(raw < 0)) % 4
                        entries.append((e, p))
                        mean[e][p % 2] += 1 if p < 2 else -1
                for e, p in entries:
                    for g, r in entries:
                        j = (p-r) % 4
                        cov[e*d*d+g][j % 2] += 1 if j < 2 else -1
            assert count == 1 << (m + 3*n - 2)
            assert all(t == [0, 0] for t in mean)
            for e, g in product(range(d*d), repeat=2):
                nonzero = e == g and (((e // d) ^ (e % d)) & mask) != 0
                assert cov[e*d*d+g] == [(count >> s) if nonzero else 0, 0]


# Dense rational matrices, including columns. No numerical eigenvalue tests.
def mat(rows):
    a = tuple(tuple(row) for row in rows)
    assert not a or all(len(row) == len(a[0]) for row in a)
    return a


def eye(n):
    return mat([int(i == j) for j in range(n)] for i in range(n))


def scale(c, A):
    return mat([c*x for x in row] for row in A)


def add(*arrays):
    assert arrays and all(len(x) == len(arrays[0]) and len(x[0]) == len(arrays[0][0]) for x in arrays)
    return mat([sum(v) for v in zip(*rows)] for rows in zip(*arrays))


def sub(A, B):
    return add(A, scale(-1, B))


def avg(arrays):
    arrays = list(arrays)
    return scale(F(1, len(arrays)), add(*arrays))


def mul(A, B):
    assert len(A[0]) == len(B)
    cols = list(zip(*B))
    return mat([sum(x*y for x, y in zip(row, col) if x and y) for col in cols] for row in A)


def times(*arrays):
    return reduce(mul, arrays)


def kron(A, B):
    return mat([x*y for x in a for y in b] for a in A for b in B)


def tensor(*arrays):
    return reduce(kron, arrays)


def inner(u, v):
    return sum(a[0]*b[0] for a, b in zip(u, v))


def quad(v, A):
    return inner(v, mul(A, v))


def inv(A):
    n = len(A)
    rows = [list(map(F, a + b)) for a, b in zip(A, eye(n))]
    for j in range(n):
        i = next(i for i in range(j, n) if rows[i][j])
        rows[i], rows[j] = rows[j], rows[i]
        rows[j] = [x/rows[j][j] for x in rows[j]]
        for i in range(n):
            if i != j:
                rows[i] = [x-rows[i][j]*y for x, y in zip(rows[i], rows[j])]
    result = mat(row[n:] for row in rows)
    assert mul(A, result) == eye(n)
    return result


def psd(A):
    # Symmetric Schur complements, including zero pivots.
    assert A == mat(zip(*A))
    while A:
        a = A[0][0]
        if a < 0 or (not a and any(A[0])):
            return False
        A = mat([r[j] - (F(r[0]*A[0][j], a) if a else 0)
                 for j in range(1, len(A))] for r in A[1:])
    return True


I = eye(2)
X = ((0, 1), (1, 0))
Z = ((1, 0), (0, -1))
B = scale(F(1, 5), ((3, 4), (4, -3)))


def effect(A, sign):
    return scale(F(1, 2), add(I, scale(sign, A)))


def shared_register():
    # A real orthogonal family of signed two-qubit observables, beta = 4/9.
    # Tensor ordering is reference, first receiver, second receiver.
    skew = ((0, -1), (1, 0))
    basis = [tensor(A, C) for A, C in product((I, X, Z), repeat=2)
             if (A, C) != (I, I)] + [tensor(skew, skew)]
    beta = F(4, len(basis))
    assert beta < 1
    for A, C in product(basis, repeat=2):
        assert A == mat(zip(*A)) and mul(A, A) == eye(4)
        assert sum(x*y for x, y in zip(sum(A, ()), sum(C, ()))) == 4*(A == C)
    # Both the signed Pauli and its local factor get the same random sign,
    # which cancels exactly in each term of the two separate averages.
    locals_ = (X, B, I, Z)
    U = avg(tensor(A, locals_[i % 4], I) for i, A in enumerate(basis))
    V = avg(tensor(A, I, locals_[(i*i+i+1) % 4]) for i, A in enumerate(basis))
    for S in (U, V):
        sq = mul(S, S)
        partial = add(*(mat(row[4*j:4*j+4] for row in sq[4*j:4*j+4]) for j in range(4)))
        assert partial == scale(beta, eye(4))
    assert mul(U, V) != mul(V, U)
    assert psd(sub(scale(beta*beta, eye(16)), times(V, U, U, V)))


def local_walk(family, eta):
    # Solve the geometric sum exactly on the 4-dimensional matrix space.
    def walk(A):
        return avg(times(U, A, U) for U in family)
    basis = [mat([int(2*i+j == t) for j in range(2)] for i in range(2)) for t in range(4)]
    columns = [sum(walk(A), ()) for A in basis]
    resolvent = inv(sub(eye(4), scale(1-eta, mat(zip(*columns)))))
    effects, biases = [], []
    for x in range(4):
        H = avg(scale((-1)**dotbit(r, x), U) for r, U in enumerate(family))
        h2 = mul(H, H)
        d = scale(eta, mul(resolvent, mat((y,) for y in sum(h2, ()))))
        D = mat([d[2*i+j][0] for j in range(2)] for i in range(2))
        assert D == add(scale(eta, h2), scale(1-eta, walk(D)))
        assert psd(D) and psd(sub(D, scale(eta, h2)))
        effects.append(D)
        biases.append(H)
    assert add(*effects) == I
    assert add(*(mul(H, H) for H in biases)) == I
    return effects, biases


def mask_split():
    p, eta, nu = 3, F(1, 4), F(1, 37)
    families = [(I, B, Z, X), (Z, X, scale(-1, I), B), (B, I, X, scale(-1, Z))]
    assert all(mul(U, U) == I for family in families for U in family)
    walks = [local_walk(family, eta) for family in families]
    c = (1+1/(1-eta))/4
    ident = eye(8)
    v = scale(F(1, 4), mat((i,) for i in (2, 1, 2, -1, 1, -1, 0, 2)))
    assert inner(v, v) == 1
    noncommuting = 0
    def lift(A, i):
        return tensor(*(A if j == i else I for j in range(p)))
    for x in range(4):
        L = [lift(add(walks[i][0][x], scale(nu, I)), i) for i in range(p)]
        H = [lift(walks[i][1][x], i) for i in range(p)]
        Linv = [inv(A) for A in L]
        N = inv(add(*Linv))
        Nv = mul(N, v)
        pieces = [mul(U, Nv) for U in Linv]
        assert add(*pieces) == v
        assert inner(v, Nv)**p <= quad(v, times(*L))
        for i, u in enumerate(pieces):
            assert mul(L[i], u) == Nv
            assert eta*inner(mul(H[i], u), mul(H[i], u)) <= quad(u, L[i]) <= inner(v, Nv)
        P = [[lift(effect(families[i][r], (-1)**dotbit(r, x)), i) for i in range(p)]
             for r in range(4)]
        W = avg(times(*row) for row in P)
        total = F(0)
        for i, j in product(range(p), repeat=2):
            u, w = pieces[i], pieces[j]
            mixed = inner(u, mul(W, w))
            total += mixed
            assert inner(u, w) >= 0
            if i == j:
                assert 2*mixed <= inner(u, u) + quad(u, H[i])
                continue
            Z2 = mul(L[i], Linv[j])
            Zi2 = mul(L[j], Linv[i])
            assert mul(Z2, u) == w
            cost, cost2 = F(0), F(0)
            for row in P:
                a, b = mul(row[i], u), mul(row[j], w)
                rest = row[3-i-j]
                noncommuting += mul(row[i], Z2) != mul(Z2, row[i])
                diff = sub(a, times(Zi2, rest, b))
                slack = quad(diff, Z2) + quad(b, mul(Zi2, sub(ident, rest)))
                assert slack == quad(a, Z2)+quad(b, Zi2)-2*inner(a, mul(rest, b))
                assert slack >= 0
                cost += quad(a, Z2)/4
                cost2 += quad(b, Zi2)/4
            assert 2*mixed <= cost + cost2
            assert cost <= c*inner(u, w) + inner(mul(H[i], u), w)/2
            assert cost2 <= c*inner(u, w) + inner(mul(H[j], w), u)/2
        assert total == quad(v, W)
    assert noncommuting > 0


def wire_privacy():
    # One position and one bit of each pad. All pad bits are independent given
    # the index permutations. A complete exposed view includes the whole table.
    laws = {}
    for d, delta, u, v in product(range(2), repeat=4):
        observed = Counter()
        for alpha, gamma, U, V in product(range(2), range(2), range(16), range(16)):
            a, b = u ^ alpha, v ^ gamma
            first, second = bits(U, 4), bits(V, 4)
            row = (a, first[2*a], first[2*a+1])
            col = (b, second[b], second[2+b])
            table = tuple(d ^ ((i ^ alpha)*(j ^ gamma)*delta) ^
                          first[2*i+j] ^ second[2*i+j] for i, j in product(range(2), repeat=2))
            out = table[2*a+b] ^ row[1+b] ^ col[1+a]
            assert out == d ^ (u*v*delta)
            observed[row, col, table] += 1
        output = d ^ (u*v*delta)
        assert len(observed) == 512 and set(observed.values()) == {2}
        assert laws.setdefault(output, observed) == observed
    assert set(laws[0]).isdisjoint(laws[1])
    # The unmasked cells over several positions are uniform shares of the output.
    for ell in range(1, 5):
        for x, r, h0, h1 in product(range(1 << ell), range(1 << ell), range(2), range(2)):
            mask = (x & r) * (h0 ^ h1)
            dist = Counter(d ^ mask for d in range(1 << ell) if weight(d) % 2 == h0)
            out = (h0, h1)[dotbit(x, r)]
            assert dist == Counter(d for d in range(1 << ell) if weight(d) % 2 == out)
        # Same nonzero mask in every position, both sampling orders.
        hypo = Counter()
        fresh = Counter()
        for r in range(1, 1 << ell):
            for b in range(2):
                coset = [x for x in range(1 << ell) if dotbit(x, r) == b]
                assert len(coset) == 1 << (ell-1)
                hypo.update((r, b, x) for x in coset)
            fresh.update((r, dotbit(r, x), x) for x in range(1 << ell))
        assert hypo == fresh


def rank(rows):
    pivots = {}
    for row in rows:
        while row:
            i = row.bit_length()-1
            if i not in pivots:
                pivots[i] = row
                break
            row ^= pivots[i]
    return len(pivots)


def powers(A, n):
    assert n >= 0 and len(A) == len(A[0])
    result = eye(len(A))
    while n:
        if n & 1:
            result = mul(result, A)
        n //= 2
        if n:
            A = mul(A, A)
    return result


def amplify(A, N):
    ident = eye(len(A))
    return sub(ident, powers(sub(ident, A), 2*N))


def threshold(factors, k):
    """Coefficient tail of the generating polynomial for the count."""
    rows = [((1,),)]
    for E in factors:
        no = sub(eye(len(E)), E)
        zero = scale(0, eye(len(rows[0])*len(E)))
        update = [zero] * (len(rows)+1)
        for j, M in enumerate(rows):
            update[j] = add(update[j], kron(M, no))
            update[j+1] = add(update[j+1], kron(M, E))
        rows = update
    return add(*rows[max(0, k):]) if k < len(rows) else scale(0, rows[0])


def finite_gl():
    # The truncated walk and its infinite limit need not commute locally.
    eta, J, N = F(1, 2), 3, 12
    tail = (1-eta)**J
    assert tail <= eta**2/2
    assert 2*(1-eta**2/2)**(2*N) < F(1, 4)
    families = [(I, B, Z, X), (Z, I, X, B)]
    families_out = []
    mismatches = 0
    for family in families:
        full, H = local_walk(family, eta)
        results, truncated = [], []
        for x in (2, 3):  # character labels (x,1)
            h2 = mul(H[x], H[x])
            short = scale(0, I)
            for _ in range(J):
                walk = avg(times(U, short, U) for U in family)
                short = add(scale(eta, h2), scale(1-eta, walk))
            assert psd(short) and psd(sub(full[x], short))
            assert psd(sub(add(short, scale(tail, I)), full[x]))
            mismatches += mul(full[x], short) != mul(short, full[x])
            truncated.append(short)
            E = amplify(short, N)
            assert psd(E) and psd(sub(I, E)) and psd(sub(scale(2*N, short), E))
            results.append((add(full[x], scale(eta**2, I)),
                            add(short, scale(eta**2+tail, I)), E))
        # Check the sharper sum before relaxing it to 2*N times identity.
        summed = add(*truncated)
        assert psd(sub(scale(1-tail, I), summed))
        assert psd(sub(scale(2*N, summed), add(*(r[2] for r in results))))
        assert psd(sub(scale(2*N, I), add(*(r[2] for r in results))))
        families_out.append(results)
    assert mismatches
    for first, second in zip(*families_out):
        def harmonic(idx):
            return inv(add(kron(inv(first[idx]), I), kron(I, inv(second[idx]))))
        full, upper = harmonic(0), harmonic(1)
        assert psd(sub(upper, full))
        assert psd(sub(add(scale(2*eta**2, eye(4)),
                           scale(2, kron(first[2], second[2]))), upper))


def binom_filter(A, L, cap):
    ident = eye(len(A))
    return add(*(scale(comb(L, j), mul(powers(A, j), powers(sub(ident, A), L-j)))
                 for j in range(cap+1)))


def alternating():
    # Compute every outcome history by projective state updates, without
    # normalization. Include the singular eigenvalues zero and one.
    start = ((1,), (0,))
    P = ((1, 0), (0, 0))
    for num, den in ((0, 1), (1, 1), (3, 5), (4, 5), (5, 13)):
        u = F(num, den)**2
        off = next(i for i in range(den+1) if i*i+num*num == den*den)
        z = F(num*off, den**2)
        Q = ((u, z), (z, 1-u))
        assert mul(Q, Q) == Q
        for L in (1, 2, 5, 7):
            probs = Counter()
            for hist in product((0, 1), repeat=L):
                state, prev, agreements = start, 1, 0
                for t, bit in enumerate(hist):
                    proj = P if t % 2 else Q
                    state = mul(proj if bit else sub(I, proj), state)
                    agreements += (bit == prev)
                    prev = bit
                chance = inner(state, state)
                assert chance == u**agreements * (1-u)**(L-agreements)
                probs[agreements] += chance
            assert sum(probs.values()) == 1
            for cap in range(L+1):
                assert sum(probs[j] for j in range(cap+1)) == binom_filter(((u,),), L, cap)[0][0]


def affine(M, y):
    A, offset = M
    return pack(dotbit(row, y) for row in A) ^ offset


def affine_laws():
    for m, n in ((1, 2), (1, 3), (2, 3), (2, 4)):
        maps = [(A, c) for A in product(range(1 << n), repeat=m) for c in range(1 << m)]
        bad = sum(rank(A) < m for A, _ in maps)
        assert F(bad, len(maps)) <= F((1 << m)-1, 1 << n)
        for v in range(1, 1 << n):
            # By translation on the offset it suffices to test (0, v).
            law = Counter((affine(M, 0), affine(M, v)) for M in maps)
            assert len(law) == 1 << (2*m) and len(set(law.values())) == 1
        for A, c in maps:
            if rank(A) == m:
                pre = Counter(affine((A, c), y) for y in range(1 << n))
                assert len(pre) == 1 << m and set(pre.values()) == {1 << (n-m)}
    # Compare the entire joint law for two children (one shared x).
    preimage, switched = Counter(), Counter()
    good = [((r,), c) for r in range(1, 4) for c in (0, 1)]
    for x in (0, 1):
        for M in product(good, repeat=2):
            for y in product(range(4), repeat=2):
                if all(affine(matrix, v) == x for matrix, v in zip(M, y)):
                    preimage[x, M, y] += 1
        for y in product(range(4), repeat=2):
            for rows in product(range(1, 4), repeat=2):
                M = tuple(((r,), x ^ dotbit(r, v)) for r, v in zip(rows, y))
                switched[x, M, y] += 1
    assert preimage == switched and len(preimage) == 288
    # On good top linear parts the two affine-bit sampling orders agree.
    for n in (1, 2, 3, 4):
        left, right = Counter(), Counter()
        for r, c in product(range(1, 1 << n), (0, 1)):
            for x in range(1 << n):
                right[r, c, x, c ^ dotbit(r, x)] += 1
                for b in (0, 1):
                    if dotbit(r, x) == c ^ b:
                        left[r, c, x, b] += 1
        assert left == right


def count_comparison():
    # Two affine maps from two bits to one bit. Use a small filter size
    # and check the actual matrix inequalities with their finite slacks.
    maps = [((a,), c) for a, c in product(range(4), range(2))]
    def response(i, x, left, right):
        ((a,), c), ((b,), d) = left, right
        if i == 0:
            obs, sign = (X, B, Z)[(a+2*b+d) % 3], x ^ c
        elif i == 1:
            obs, sign = (B, Z, X)[(2*a+b+c) % 3], x ^ d
        else:
            obs, sign = (Z, X, B)[(a+b+d+2*c) % 3], x ^ c ^ d
        return effect(obs, (-1)**sign)
    def law(prefix):
        return [(x, A, C) for x, A, C in product((0, 1), maps, maps)
                if all(affine(M, y) == x for M, y in zip((A, C), prefix))]
    def F_at(i, prefix):
        return avg(response(i, *instance) for instance in law(prefix))
    noncommuting = 0
    for i in range(3):
        assert F_at(i, ()) == scale(F(1, 2), I)
        for prefix in [()] + [(v,) for v in range(4)]:
            base = F_at(i, prefix)
            children = [F_at(i, prefix+(y,)) for y in range(4)]
            diffs = [sub(A, base) for A in children]
            # Affine second moment, here with the sharper (2^m-1)/2^n
            assert psd(sub(scale(F(1, 4), I), avg(mul(D, D) for D in diffs)))
            R = binom_filter(base, 3, 0) if prefix else I
            prev = sub(I, mul(R, R))
            new_hits, compressed = [], []
            for Fnext in children:
                Rnext = binom_filter(Fnext, 3, len(prefix))
                nxt = sub(I, mul(Rnext, Rnext))
                C = times(R, nxt, R)
                N = 2
                Q = times(R, amplify(C, N), R)
                new_hits.append(Q)
                compressed.append(C)
                noncommuting += mul(R, nxt) != mul(nxt, R)
                assert psd(Q) and psd(sub(I, add(prev, Q)))
                assert psd(sub(scale(2*N, times(R, C, R)), Q))
                # Exclusive-increment bound with 1/sqrt(2N+1) bounded by 1/2.
                assert psd(sub(add(prev, Q, scale(F(1, 2), I)), nxt))
                leakage = times(powers(sub(I, C), N), C, powers(sub(I, C), N))
                assert psd(sub(scale(F(1, 2*N+1), I), leakage))
            assert psd(sub(scale(2*N, times(R, avg(compressed), R)), avg(new_hits)))
    assert noncommuting
    # Actual effects share a draw. Products of separately averaged effects
    # need not give the same threshold probability.
    instances = law((1, 3))
    actual = avg(threshold([response(i, *z) for i in range(3)], 2) for z in instances)
    independent = threshold([F_at(i, (1, 3)) for i in range(3)], 2)
    assert actual != independent and psd(actual) and psd(sub(eye(8), actual))
    # Explicitly exercise the pivotal substitution for each local position.
    old = [scale(F(1, 2), effect(A, 1)) for A in (B, Z, X)]
    new = [scale(F(1, 2), effect(A, 1)) for A in (Z, X, B)]
    total = [add(P, Q) for P, Q in zip(old, new)]
    for counts in product(range(3), repeat=2):
        k1, k2 = 1+counts[0], 1+counts[1]
        k = k1+k2-1
        bound = add(threshold(old, k1), threshold(new, k2))
        assert psd(sub(bound, threshold(total, k)))
        for i in range(3):
            mixed = [old[j] if j < i else total[j] for j in range(3)]
            delta = sub(threshold(mixed, k), threshold(mixed[:i]+[old[i]]+mixed[i+1:], k))
            rest = [j for j in range(3) if j != i]
            pivotal = scale(0, eye(8))
            for flags in product((0, 1), repeat=2):
                if sum(flags) != k-1:
                    continue
                row = list(mixed)
                row[i] = new[i]
                for flag, j in zip(flags, rest):
                    row[j] = mixed[j] if flag else sub(I, mixed[j])
                pivotal = add(pivotal, tensor(*row))
            assert delta == pivotal


def separated_spectra():
    # An exact block-column example for the separated-spectrum estimate.
    # The high spaces do not commute with the predecessor low space.
    P = effect(Z, 1)
    G = scale(F(1, 4), P)
    prev = add(G, scale(F(4, 5), sub(I, P)))
    highs = [effect(A, 1) for A in (X, B, scale(-1, B), scale(-1, X))]
    gap = F(1, 2)
    XX, YY = [], []
    for i, proj in enumerate(highs):
        assert mul(P, proj) != mul(proj, P)
        high, low = F(3, 4)+F(i, 16), F(i, 16)
        nxt = add(scale(high, proj), scale(low, sub(I, proj)))
        V = mul(proj, P)
        W = times(proj, sub(nxt, prev), P)
        assert W == sub(mul(nxt, V), mul(V, G))
        XX.append(times(P, proj, P))
        YY.append(times(P, sub(nxt, prev), proj, sub(nxt, prev), P))
    assert psd(sub(avg(YY), scale(gap*gap, avg(XX))))
    # Exact scalar check of how error constants vanish for large parameters.
    regimes = set()
    for lam in (2**12, 2**14, 2**16):
        for c in (1, 3, 7):
            for h in (1, 2, 9):
                D = 2*c+h+4
                C = 4*(D+c+h+5)
                a = F(1, lam**C)
                assert 2*lam**(2*c+h) < lam**D
                assert (3*lam+1)*a < 1
                assert 2**(2*lam) > lam**(2*C+1)
                # Use b0<=2^(-2 lambda). Verify squared bounds, no roots.
                u = (3*lam+1)*a + F(1, 1 << (4*lam))
                factor = 2*lam**(D+c+h)
                assert factor*(lam*a+u) < F(1, 4)
                assert 4*factor**2*u < F(1, 16)
                alpha = 2*(2*F(1, 1 << lam)/a**2 +
                           2*F(1, 1 << (4*lam)) + 2*F(1, 1 << (2*lam)))/a**2
                regimes.add(alpha < a)
                # The theorem needs eventual smallness. Check both sides
                # of the crossover, including large proof exponents at 4096.
                power = 5*C*(lam.bit_length()-1)
                if lam >= power+3:
                    assert alpha < a
                if lam <= power+2:
                    assert alpha >= a
                if lam >= 2**14:
                    assert alpha < a
    assert regimes == {False, True}


def paths():
    # Compare direct path sampling with two successive preimage draws.
    # Average over a small set of full-rank linear parts and every offset.
    # Each experiment below integrates out the old on-path x and matrices.
    tags = [(0, 0), (1, 1), (1, 0), (0, 1)]
    def child_counts(rows, m):
        assert all(rank(A) == m for A in rows)
        maps = [(A, c) for A in rows for c in range(1 << m)]
        freq = Counter()
        for x in range(1 << m):
            preimages = Counter()
            for M in maps:
                for y in range(1 << (m+1)):
                    if affine(M, y) == x:
                        preimages[y] += 1
            assert sum(preimages.values()) == 2*len(maps)
            for first, second in product(preimages, repeat=2):
                freq[x, first, second] += preimages[first]*preimages[second]
        return freq
    top = child_counts([(1,), (2,), (3,)], 1)
    lower = child_counts([(3, 6), (1, 4), (2, 5)], 2)
    for path in product((0, 1), repeat=2):
        a, b = path
        recursive, direct = Counter(), Counter()
        for (x0, u, v), w0 in top.items():
            for (x1, r, s), w1 in lower.items():
                if x1 != (u, v)[a]:
                    continue
                # A second-digit array is shared even with a ciphertext
                # that left the path at the first digit. Its input stays put.
                views = tuple((2, (r, s)[j]) if i == a else (1, (u, v)[i])
                              for i, j in tags)
                advice = ((u, v)[:a], (r, s)[:b])
                recursive[views, advice, (r, s)[b]] += w0*w1
        for sibling1, sibling2, label in product(range(4), range(8), range(8)):
            views = []
            for i, j in tags:
                if i != a:
                    views.append((1, sibling1))
                elif j != b:
                    views.append((2, sibling2))
                else:
                    views.append((2, label))
            advice = ((sibling1,)*a, (sibling2,)*b)
            direct[tuple(views), advice, label] += 1
        norms = sum(recursive.values()), sum(direct.values())
        assert len(recursive) == len(direct) == 256
        assert all(recursive[t]*norms[1] == w*norms[0] for t, w in direct.items())


def common_draw():
    # Lemma 4 (common-draw substitution). Each outcome of one common random
    # choice changes all three local effects. The average has a small
    # nonzero eigenvalue and its two summands do not commute.
    z = F(1, 256)
    v = F(1-z*z, 1+z*z)
    w = 2*z/(1+z*z)
    rows = []
    for sign in (-1, 1):
        obs = add(scale(v, Z), scale(sign*w, X))
        assert mul(obs, obs) == I
        rows.append([effect(obs, 1), effect(obs, -1), effect(obs, 1)])
    assert times(rows[0][0], rows[1][0]) != times(rows[1][0], rows[0][0])
    filters = []
    for col in zip(*rows):
        M = avg(col)
        R = binom_filter(M, 3, 1)
        S = sub(I, mul(R, R))
        filters.append(S)
        assert psd(sub(scale(z*z, I), times(sub(I, S), M, sub(I, S))))
    for k in range(1, 4):
        lhs = avg(threshold(row, k) for row in rows)
        rhs = threshold(filters, k)
        assert psd(add(sub(rhs, lhs), scale(3*(z*z+2*z), eye(8))))
        for i in range(3):
            before = avg(threshold(filters[:i]+row[i:], k) for row in rows)
            after = avg(threshold(filters[:i+1]+row[i+1:], k) for row in rows)
            assert psd(add(sub(after, before), scale(z*z+2*z, eye(8))))


def layer_formats():
    # Deterministic toy tapes and a toy pad ONLY for correctness. Security of
    # a missing slot uses the pad comparison in the proof, not this function.
    g, w = 4, 9
    mask = (1 << g)-1
    def pad(seed, length):
        return pack(dotbit(seed, 1 + (i*5+2) % 7) for i in range(length))
    def generate(pairs, n, counter):
        m = len(pairs)
        def take(width):
            nonlocal counter
            counter += 1
            return ((counter**3 + 23*counter + 41) >> 2) & ((1 << width)-1)
        table, Y, public = {}, {}, {}
        raw = [[0, 0] for _ in range(n)]
        for j, (h0, h1) in enumerate(pairs):
            shares = [take(g) for _ in range(n)]
            shares.append(reduce(xor, shares, h0))
            for t, share in enumerate(shares):
                u, v = take(1), take(1)
                U = [take(g) for _ in range(4)]
                V = [take(g) for _ in range(4)]
                for a, b in product((0, 1), repeat=2):
                    k = 2*a+b
                    table[j, t, a, b] = (share ^ ((a ^ u)*(b ^ v)*(h0 ^ h1))
                                          ^ U[k] ^ V[k])
                for bit in (0, 1):
                    a, b = bit ^ u, bit ^ v
                    Xlab = a + 2*U[2*a] + (U[2*a+1] << (g+1))
                    Y[j, t, bit] = b + 2*V[b] + (V[2+b] << (g+1))
                    if t < n:
                        raw[t][bit] |= Xlab << (j*w)
                    elif bit:
                        public[j] = Xlab
        slots, labels = {}, []
        for t in range(n):
            swap, now = take(1), []
            for bit in (0, 1):
                idx, seed = swap ^ bit, take(g-1)
                slots[t, idx] = raw[t][bit] ^ pad(seed, m*w)
                now.append(2*seed + idx)
            labels.append(tuple(now))
        def evaluate(active, M):
            rows, offset = M
            assert len(active) == n and len(rows) == m
            opened = [slots[t, key & 1] ^ pad(key >> 1, m*w)
                      for t, key in enumerate(active)]
            answer = []
            for j in range(m):
                total = 0
                for t in range(n+1):
                    xlab = (opened[t] >> (j*w)) if t < n else public[j]
                    v = ((rows[j] >> t) if t < n else (offset >> j)) & 1
                    ylab = Y[j, t, v]
                    a, b = xlab & 1, ylab & 1
                    total ^= (table[j, t, a, b] ^ ((xlab >> (1+b*g)) & mask)
                              ^ ((ylab >> (1+a*g)) & mask))
                answer.append(total)
            return answer
        return labels, evaluate
    def select(pairs, x):
        return [p[(x >> i) & 1] for i, p in enumerate(pairs)]
    # All affine selectors on a two-output, two-input layer, including rank loss.
    for pairs in ([(5, 7), (2, 14)], [(10, 10), (3, 3)]):
        Z, evaluate = generate(pairs, 2, 12)
        for r, s, c, y in product(range(4), repeat=4):
            M = ((r, s), c)
            assert evaluate(select(Z, y), M) == select(pairs, affine(M, y))
    # Honest layers in reverse order. Equality of alternatives handles ANY rank.
    for handle in range(16):
        V = [handle]
        stages = []
        for n in (1, 2, 3, 4):
            Z, evaluate = generate([(v, v) for v in V], n, 10+n+handle)
            V = select(Z, 0)
            stages.append((evaluate, ((0,)*max(1, n-1), handle % (1 << max(1, n-1)))))
        for evaluate, M in reversed(stages):
            V = evaluate(V, M)
        assert V == [handle]
    # The same fixed layer data represents every possible bottom preimage.
    pairs = [(3, 11)]
    stages = []
    for n, M in [(1, ((1,), 1)), (2, ((3,), 0)), (3, ((3, 6), 2))]:
        pairs, evaluate = generate(pairs, n, 20+n)
        stages.append((evaluate, M))
    out = Counter()
    for y in range(8):
        V, bit = select(pairs, y), y
        for evaluate, M in reversed(stages):
            V = evaluate(V, M)
            bit = affine(M, bit)
        assert V == [(3, 11)[bit]]
        out[bit] += 1
    assert out == {0: 4, 1: 4}
    # With the inactive slot uniform, the exposed joint law includes the
    # selected seed, its permuted index and both public slots.
    for output in range(4):
        laws = []
        for y in (0, 1):
            counts = Counter()
            for swap, seed, idle in product((0, 1), range(8), range(4)):
                idx = y ^ swap
                cells = [idle, idle]
                cells[idx] = output ^ pad(seed, 2)
                counts[tuple(cells), idx, seed] += 1
            laws.append(counts)
        assert laws[0] == laws[1]


def header_laws():
    # Arbitrary designated position, with unchanged real sibling headers.
    for q, K in [(1, 3), (3, 2), (5, 1)]:
        mask = (1 << K)-1
        keys = range(1 << K)
        for i in range(q):
            old, new = Counter(), Counter()
            for U in product(keys, repeat=q):
                for e in keys:
                    header = [(key, key) for key in U]
                    header[i] = (U[i] ^ e, U[i] ^ e ^ mask)
                    old[tuple(header), U, e] += 1
                for a in keys:
                    header = [(key, key) for key in U]
                    header[i] = (a, a ^ mask)
                    e = U[i] ^ a
                    got = tuple((left & (mask ^ e)) | (right & e)
                                for left, right in header)
                    assert got == U
                    new[tuple(header), U, e] += 1
            assert old == new and all(v == 1 for v in new.values())


def capacity():
    # Exact affine mass and fiber size including repeated selectors.
    for h in range(1, 4):
        for m in range(1, 5):
            for rows in product(range(1 << h), repeat=m):
                law = Counter(pack(dotbit(row, e) for row in rows) ^ 1 for e in range(1 << h))
                r = rank(rows)
                assert len(law) == 1 << r and set(law.values()) == {1 << (h-r)}
    for q, K in product(range(1, 5), range(1, 4)):
        rows = [1 << (i % K) for i in range(q*K)]
        assert rank(rows) == K
        assert rank([1 << i for i in range(q*K)]) == q*K
    # Every binary 2-by-2 decoder, all nonempty release subsets, all offsets.
    for rows in product(range(4), repeat=2):
        linear = [pack(dotbit(row, e) for row in rows) for e in range(4)]
        for mask in range(1, 16):
            allowed = [e for e in range(4) if mask >> e & 1]
            image = {linear[e] for e in allowed}
            for offset in range(4):
                hits = sum(any(u == (offset ^ linear[e]) for e in allowed)
                           for u in range(4))
                assert hits == len(image)
            assert (len(image) == 1 << rank(rows)) == (image == set(linear))
            if len(allowed) in (1, 2, 4):  # affine subsets of F_2^2
                directions = [e ^ allowed[0] for e in allowed]
                assert len(image) == 1 << rank(linear[v] for v in directions)
            if rows == (1, 2) and allowed == [0, 3]:
                assert F(len(image), 4) == F(1, 2) and rank(rows) == 2
    # Randomized decoder channels on a three-point alphabet. All entries on
    # the 1/3 grid, allowing failures. Optimize over the encoder exactly.
    laws = [tuple(F(x, 3) for x in raw) for raw in product(range(4), repeat=3)
            if sum(raw) <= 3]
    for p in [(F(1, 3),)*3, (F(1, 6), F(1, 2), F(1, 3))]:
        for N in (1, 2, 3):
            score = max(sum(p[i]*max(d[i] for d in family) for i in range(3))
                        for family in product(laws, repeat=N))
            assert score == sum(sorted(p, reverse=True)[:N])
    # Maximally mixed block and a fixed arbitrary direct-label table. The g-bit
    # selected handle is uniform for each active Y index and both inputs.
    for table in ((3, 1, 2, 3), (0, 0, 0, 0), (0, 2, 1, 3)):
        for b, v0, v1 in product(range(2), range(4), range(4)):
            law = Counter()
            for a, u0, u1 in product(range(2), range(4), range(4)):
                handle = table[2*a+b] ^ (u0, u1)[b] ^ (v0, v1)[a]
                law[handle] += 1
            assert law == {h: 8 for h in range(4)}
            for left, right in product(range(2), repeat=2):
                answers = Counter()
                for handle, mult in law.items():
                    answers[(left, right)[handle & 1] ^ (handle >> 1)] += mult
                assert answers == {0: 16, 1: 16}


def tags_lengths():
    for B, depth in ((2, 2), (2, 3), (4, 1)):
        size = B**depth
        for q in range(1, 5):
            bad = sum(len(set(tags)) != q for tags in product(range(size), repeat=q))
            assert F(bad, size**q) <= F(comb(q, 2), size)
    # Every overfull event in a three-outcome accounting has an overfull child.
    for q in range(1, 7):
        for t in range(q+1):
            for left in range(q+2):
                for right in range(q+2-left):
                    if left+right > q:
                        assert left > t or right > q-t
    for lam in range(2, 513):
        B = 1 << (lam-1).bit_length()
        assert lam <= B < 2*lam
        w0 = 10*lam.bit_length()
        samples = 2*((lam+1)*w0+2*lam)
        b = (2*lam**2).bit_length()
        assert 4*samples*lam**2 < 1 << w0
        assert b <= 2*lam.bit_length()+1
        assert samples*(w0-b)-lam*w0-2*lam >= 1
        kappa = samples*lam*w0+lam*w0+samples*b+2*lam
        g = 1+kappa
        w = 1+2*g
        nprev, positions, overhead = 1, 0, 0
        c0 = (lam+1)*w0
        for d in range(lam+1):
            nd = (d+1)*lam
            if d:
                assert nd-nprev == lam
            slots = nprev*(nd+1)
            positions += slots*(B if d else 1)
            overhead += slots*(4*g+2*w*c0)+nprev*w+2*nd*nprev*w
            nprev = nd
        L = nprev*g
        n = L+lam
        K = L+3*n-2
        J = K+positions
        H = lam*(B.bit_length()-1)+2*K*c0+n+overhead
        # Independent counts by field type: constant and ordinary columns.
        row_count = 1 + lam**2*(lam+1)//2
        ordinary = lam + lam**3*(lam+1)*(lam+2)//3
        entries = row_count + ordinary
        assert J == K+lam+1+B*(entries-lam-1)
        assert H == (lam*(lam-1).bit_length() + n + 4*g*entries
                     + (row_count+2*ordinary)*w + 2*(K+w*entries)*c0)
        if lam == 4:
            assert (kappa, n, K, H) == (39944, 798904, 3195610, 17592706851)


def verify_batch():
    tests = [
        ("Hankel covariance, ordered edges, decryption", blocks),
        ("One-block overlap and noncommuting marginals", shared_register),
        ("Common-mask mixed terms and harmonic split", mask_split),
        ("Noncommuting truncation and amplified GL effects", finite_gl),
        ("Alternating projection histories and binomial filters", alternating),
        ("Affine independence, rank, coupled sampling orders", affine_laws),
        ("Affine increments, filtered tests, pivotal count comparison", count_comparison),
        ("Common draw across three receivers and each substitution", common_draw),
        ("Separated spectral spaces and asymptotic error parameters", separated_spectra),
        ("Direct prefix sampler and digit reuse across prefixes", paths),
        ("Active row privacy and common-mask sampling", wire_privacy),
        ("Compressed label layers, suffix preimages and reverse evaluation", layer_formats),
        ("Single changed header with real siblings", header_laws),
        ("Exact opening capacity, random decoders and handle counts", capacity),
        ("Tag collisions, LWE budget and length formulas", tags_lengths),
    ]
    for label, test in tests:
        test()
        print("PASS", label, flush=True)
    print("Fresh batches passed all %d checks." % len(tests))


# Common recovery, normalized projections and commuting interfaces

def tr(a):
    return mat(zip(*a))


def dot(u, v):
    return sum(x*y for x, y in zip(u, v) if x and y)


def block(a, b, c, d):
    return mat([x+y for x, y in zip(a, b)] + [x+y for x, y in zip(c, d)])


def col(*xs):
    return mat((x,) for x in xs)


def proj(v):
    assert inner(v, v) == 1
    return mul(v, tr(v))


def test_filters():
    # Full distribution of the agreement count on three nontrivial planes.
    p = ((1, 0), (0, 0))
    for x, y in [(3, 4), (5, 12), (7, 24)]:
        q = scale(F(1, x*x+y*y), ((x*x, x*y), (x*y, y*y)))
        u = q[0][0]
        assert mul(q, q) == q
        for n in (1, 4, 7):
            hist = [F(0)]*(n+1)
            for outcomes in product(range(2), repeat=n):
                prev, count, state = 1, 0, col(1, 0)
                for j, b in enumerate(outcomes):
                    meas = (q, p)[j % 2]
                    state = mul(meas if b else sub(eye(2), meas), state)
                    count += int(prev == b)
                    prev = b
                hist[count] += inner(state, state)
            assert hist == [comb(n, j)*u**j*(1-u)**(n-j) for j in range(n+1)]
            for j in range(n+1):
                assert binom_filter(((u,),), n, j)[0][0] == sum(hist[:j+1])
    # Check the angle of the two reflections on rational input planes.
    for num, den in [(7, 25), (9, 41), (20, 101)]:
        u = F(num, den)
        z = F({25: 24, 41: 40, 101: 99}[den], den)
        v = col(u, z)
        step = mul(sub(scale(2, proj(v)), eye(2)), ((-1, 0), (0, 1)))
        for j in range(8):
            actual = mul(powers(step, j), v)[0][0]
            target = sum((-1)**k*comb(2*j+1, 2*k+1)*u**(2*k+1)*z**(2*j-2*k)
                         for k in range(j+1))
            assert actual == target
    # Floating-point consistency of the normalization angle.
    for c in (0.125, 0.375, 0.625):
        for h in (33, 129):
            for i in range(101):
                t = sqrt(c)*i/100
                theta = asin(min(t/sqrt(c), 1))
                g = sin(theta/h)/t if t else 1/(h*sqrt(c))
                assert 0 <= g <= 1
                assert abs(sin(h*asin(t*g)) - i/100) < 1e-12


# The following toy has four possible symbols, two specified correct projections
# from noncommuting bases, and a non-spectral projection on an extended space.
TAU = F(1, 32)
C = F(1, 4) + 3*TAU
DELTA = TAU**2


def walk_instance(vectors):
    ident = eye(4)
    clean = mat(eye(2) + ((0, 0), (0, 0)))
    vectors = [mul(clean, v) for v in vectors]
    pr = list(map(proj, vectors))
    assert mul(pr[0], pr[1]) != mul(pr[1], pr[0])
    f = times(tr(clean), avg(pr), clean)
    # L=1 gives I-F. Here F(I-F)=(12/25)^2 I so a rational dilation suffices.
    off = scale(F(12, 25), eye(2))
    assert mul(f, sub(eye(2), f)) == mul(off, off)
    r = block(sub(eye(2), f), off, off, f)
    assert mul(r, r) == r and tr(r) == r
    assert times(tr(clean), r, clean) == binom_filter(f, 1, 0)
    s = sub(ident, r)

    def phi(a):
        return scale(1/C, avg(times(r, p, a, p, r) for p in pr))

    assert psd(sub(r, phi(ident)))
    # Solve exactly for the two compressions <v_t|D|v_t> of the infinite walk.
    a = mat([inner(v, mul(r, w))**2 for w in vectors] for v in vectors)
    d = mul(inv(sub(eye(2), scale((1-TAU)/(2*C), a))),
            col(*(quad(v, s) for v in vectors)))
    D = add(s, scale((1-TAU)/C, avg(scale(d[t][0], times(r, p, r)) for t, p in enumerate(pr))))
    assert D == add(s, scale(1-TAU, phi(D)))
    assert psd(D) and psd(sub(ident, D)) and mul(s, D) == mul(D, s) == s
    A = add(D, scale(DELTA, ident))
    assert psd(sub(mul(A, A), s))
    assert psd(sub(A, scale(1-TAU, phi(A))))
    partial = scale(0, ident)
    for j in range(1, 6):
        partial = add(s, scale(1-TAU, phi(partial)))
        tail = sub(D, partial)
        assert psd(tail) and psd(sub(scale((1-TAU)**j, ident), tail))
    e = sub(ident, powers(sub(ident, partial), 8))
    assert psd(sub(scale(8, partial), e)) and psd(sub(e, partial))
    return A, r, s, pr


def test_walk():
    one = walk_instance([col(1, 0), col(F(7, 25), F(24, 25))])
    two = walk_instance([col(F(3, 5), F(-4, 5)), col(F(117, 125), F(44, 125))])

    def lift(i, x):
        return kron(x, eye(4)) if i == 0 else kron(eye(4), x)

    a = [lift(i, data[0]) for i, data in enumerate((one, two))]
    r = [lift(i, data[1]) for i, data in enumerate((one, two))]
    s = [lift(i, data[2]) for i, data in enumerate((one, two))]
    p = [[lift(i, x) for x in data[3]] for i, data in enumerate((one, two))]
    win = avg(mul(p[0][j], p[1][j]) for j in range(2))
    assert win != mul(avg(p[0]), avg(p[1]))
    w = col(*(F({0: 1, 1: -1, 4: 1, 5: 1}.get(i, 0), 2) for i in range(16)))
    assert inner(w, w) == 1
    ainv = [inv(x) for x in a]
    hvec = mul(inv(add(*ainv)), w)
    h = inner(w, hvec)
    pieces = [mul(x, hvec) for x in ainv]
    assert add(*pieces) == w
    cross = inner(*pieces)
    assert cross >= 0
    weighted = []
    for i, v in enumerate(pieces):
        j = 1-i
        assert mul(a[i], v) == hvec and quad(v, a[i]) <= h
        assert quad(v, s[i]) <= h
        z2 = mul(a[i], ainv[j])
        assert mul(z2, v) == pieces[j]
        assert any(mul(z2, op) != mul(op, z2) for op in p[i])
        def cost(u):
            return sum(quad(mul(op, u), z2) for op in p[i])/F(2)
        good, bad = cost(mul(r[i], v)), cost(mul(s[i], v))
        assert good <= C*cross/(1-TAU)
        assert bad <= (1+DELTA)*quad(v, mul(s[i], ainv[j])) <= 2*h
        assert (cost(v)-good-bad)**2 <= 4*good*bad
        weighted.append(cost(v))
    assert 2*inner(pieces[0], mul(win, pieces[1])) <= sum(weighted)
    # Bound the two diagonal terms by the one-site effects. Keep the
    # measured cross-term costs instead of the asymptotic 6 p^2 sqrt(h).
    diagonal = sum(quad(v, avg(p[i])) for i, v in enumerate(pieces))
    score = quad(w, win)
    assert score == F(49, 100)
    assert C/(1-TAU) < score <= diagonal + sum(weighted) < 1


def test_panel():
    # IID symbols from three different four-outcome PVMs; no assumed common basis.
    ident = eye(4)
    had = scale(F(1, 2), mat([(-1)**parity(i & j) for j in range(4)] for i in range(4)))
    rot = scale(F(1, 5), ((3, 4, 0, 0), (0, 0, 3, 4), (4, -3, 0, 0), (0, 0, 4, -3)))
    fam = [[proj(col(*v)) for v in basis] for basis in (ident, had, rot)]
    center = scale(F(1, 4), ident)
    assert all(add(*pv) == ident for pv in fam)
    T = len(fam)
    symbols = list(product(range(4), repeat=T))
    ps = {a: [fam[i][a[i]] for i in range(T)] for a in symbols}
    fs = {a: avg(ps[a]) for a in symbols}
    rs = {a: binom_filter(fs[a], 4, 1) for a in symbols}
    assert avg(fs.values()) == center
    assert all(psd(sub(scale(C, ident), mul(fs[a], rs[a]))) for a in symbols)
    # Even after fixing a sampled position, words with a free singleton vanish.
    panel = [a for a in symbols if a[0] == 1]
    centered = {a: [sub(p, center) for p in ps[a]] for a in panel}
    moments = avg(powers(sub(fs[a], center), 4) for a in panel)
    words = []
    for word in product(range(T), repeat=4):
        term = avg(times(*(centered[a][i] for i in word)) for a in panel)
        if any(word.count(i) == 1 for i in (1, 2)):
            assert term == scale(0, ident)
        words.append(term)
    assert avg(words) == moments and psd(moments)
    # Compressed recursion and independent expansion over index words. Here
    # sigma is evaluated for each fixed subset directly, not via a tail bound.
    def compressed(a, steps):
        ans = scale(0, ident)
        r, reject = rs[a], sub(ident, rs[a])
        for _ in range(steps):
            ans = add(reject, scale((1-TAU)/C, avg(times(r, p, ans, p, r) for p in ps[a])))
        return ans
    for a in symbols[::7]:
        r, contributions = rs[a], []
        for j in range(3):
            vals = []
            for word in product(range(T), repeat=j):
                v = ident
                for t in word:
                    v = times(ps[a][t], r, v)
                vals.append(times(tr(v), sub(ident, r), v))
            contributions.append(scale(((1-TAU)/C)**j, avg(vals)))
        ans = compressed(a, 3)
        assert ans == add(*contributions)
        assert psd(ans) and psd(sub(ident, ans))
    # Check the pull-through/telescoping estimate with repeated indices too.
    for word in ((0,), (0, 0), (2, 1), (1, 0, 1)):
        fixed = sorted(set(word))
        groups = defaultdict(list)
        for a in symbols:
            groups[tuple(a[i] for i in fixed)].append(a)
        for group in groups.values():
            prefix = ident
            estimate = scale(0, ident)
            reject = avg(sub(ident, rs[a]) for a in group)
            for t in word:
                estimate = add(estimate, times(tr(prefix), reject, prefix))
                prefix = mul(ps[group[0]][t], prefix)
            estimate = add(estimate, times(tr(prefix), reject, prefix))
            def word_score(a):
                v = ident
                for t in word:
                    v = times(ps[a][t], rs[a], v)
                return times(tr(v), sub(ident, rs[a]), v)
            assert psd(sub(scale(1+len(word), estimate), avg(word_score(a) for a in group)))


def test_root_laws():
    # The offset identity uses no cryptographic property of the function.
    def toy(u, r):
        return ((u*r) ^ (r+1) ^ (u << (r % 3))) & 7
    for ell in (1, 2, 3):
        d = 1 << ell
        prescribed = Counter()
        independent = Counter()
        for u, r in product(range(4), repeat=2):
            for z in range(8):
                b = (z ^ toy(u, r)) % d
                independent[r, b, u, z] += 1
            for b, top in product(range(d), range(8//d)):
                z = top*d + (b ^ (toy(u, r) % d))
                prescribed[r, b, u, z] += 1
        assert prescribed == independent
        for z in range(8):
            law = Counter(tuple((h ^ z) % d for h in values) for values in product(range(8), repeat=3))
            assert len(law) == d**3 and set(law.values()) == {(8//d)**3}
    # Actual slot and changed filler vs sampling both slots before the column.
    def pad(z):
        return (z*z+3*z+1) & 3
    for a, b in product(range(4), repeat=2):
        for bit in range(2):
            tails = a, b
            before, after = Counter(), Counter()
            for j, s0, s1 in product(range(2), range(3), range(3)):
                slots = [0, 0]
                slots[j], slots[1-j] = tails[bit] ^ pad(s0), tails[1-bit] ^ pad(s1)
                before[j, s0, tuple(slots)] += 1
                slots[j], slots[1-j] = a ^ pad(s0), b ^ pad(s1)
                after[j ^ bit, (s0, s1)[bit], tuple(slots)] += 1
            assert before == after
    # Both header samplers agree, including the selected vector.
    one, two = Counter(), Counter()
    for key, v in product(range(8), repeat=2):
        e = v
        pairs = tuple((x ^ y, x ^ y ^ 1) for x, y in zip(bits(key, 3), bits(e, 3)))
        one[key, e, pairs] += 1
        pairs = tuple((x, 1-x) for x in bits(v, 3))
        assert tuple(pairs[i][s] for i, s in enumerate(bits(v ^ key, 3))) == bits(key, 3)
        two[key, v ^ key, pairs] += 1
    assert one == two


def test_erased_gate():
    # Arbitrary two-input terminal truth tables, including a repeated-wire gate.
    # Even the exposed active pad tape is retained, with the unused segment of
    # that tape going to a cell whose other port is inactive.
    for same in (False, True):
        laws = {}
        for truth, x, y in product(range(16), range(2), range(2)):
            if same and x != y:
                continue
            answer = (truth >> (2*x+y)) & 1
            seen = Counter()
            for perm1, perm2, a, b in product(range(2), range(2), range(4), range(4)):
                if same and perm1 != perm2:
                    continue
                row, column = x ^ perm1, y ^ perm2
                # a,b are the two active two-bit tapes at ports 1,2;
                # disjoint even if those ports use the same wire.
                for unused in range(16):
                    u = [0]*4
                    v = [0]*4
                    u[2*row:2*row+2] = bits(a, 2)
                    u[2*(1-row):2*(1-row)+2] = bits(unused, 2)
                    v[column], v[2+column] = bits(b, 2)
                    v[1-column], v[3-column] = bits(unused >> 2, 2)
                    table = tuple(((truth >> (2*(i ^ perm1)+(j ^ perm2))) & 1) ^ u[2*i+j] ^ v[2*i+j]
                                  for i, j in product(range(2), repeat=2))
                    assert (table[2*row+column] ^ ((a >> column) & 1) ^ ((b >> row) & 1)) == answer
                    seen[row, column, a, b, table] += 1
            assert laws.setdefault(answer, seen) == seen
        assert set(laws[0]).isdisjoint(laws[1])
    # Evaluate each affine output via individual AND/XOR gates, including
    # its offset. Compare the complete label fibres with the packed map.
    for row0, row1, c in product(range(1, 8), range(1, 8), range(4)):
        if row0 == row1:
            continue
        rows = (row0, row1)
        fibres = defaultdict(list)
        for y in range(8):
            fibres[affine((rows, c), y)].append(y)
        assert sorted(map(len, fibres.values())) == [2]*4
        for labels in (((4, 9), (7, 3)), ((1, 1), (5, 0))):
            for x, inputs in fibres.items():
                expected = tuple(p[v] for p, v in zip(labels, bits(x, 2)))
                for y in inputs:
                    out = list(bits(c, 2))
                    for j, row in enumerate(rows):
                        for a, b in zip(bits(row, 3), bits(y, 3)):
                            out[j] ^= a & b
                    assert tuple(p[v] for p, v in zip(labels, out)) == expected


def test_count():
    # One output bit and two-bit child labels. Enumerate both affine laws.
    maps = list(product(range(4), range(2)))
    def at(f, y):
        return parity(f[0] & y) ^ f[1]
    for x in (0, 1):
        for u, v in product(range(4), repeat=2):
            val = sum((2*int(at(f, u) == x)-1)*(2*int(at(f, v) == x)-1) for f in maps)
            assert val == 8*(u == v)
    pre = Counter((x, f, y) for x in (0, 1) for f in maps if f[0] for y in range(4) if at(f, y) == x)
    fresh = Counter((x, (row, parity(row & y) ^ x), y)
                    for x in (0, 1) for row in range(1, 4) for y in range(4))
    assert pre == fresh
    p0, p1 = proj(col(1, 0)), proj(col(F(3, 5), F(4, 5)))
    identity = eye(2)
    effects = (p0, p1, sub(identity, p0), scale(F(1, 3), identity))
    def test(x, f, g):
        return effects[0 if at(f, 1) == x else 1 if at(g, 3) == x else 3]
    def average_effect(prefix):
        return avg(test(x, f, g) for x in range(2) for f, g in product(maps, repeat=2)
                    if all(x == at(m, y) for m, y in zip((f, g), prefix)))
    # F0 does not satisfy a tiny mean hypothesis. The zeroth filter is real.
    zeroth = average_effect(())
    assert not psd(sub(scale(F(1, 16), identity), zeroth))
    s0 = sub(identity, powers(binom_filter(zeroth, 4, 0), 2))
    assert psd(scale(16, zeroth)) and psd(sub(scale(16, zeroth), s0))
    assert s0 != scale(0, identity)
    noncommuting = False
    for prefix in [()] + [(y,) for y in range(4)]:
        parent = average_effect(prefix)
        children = [average_effect(prefix+(y,)) for y in range(4)]
        var = avg(powers(sub(y, parent), 2) for y in children)
        assert psd(sub(scale(F(1, 4), identity), var))
        for child in children:
            noncommuting |= mul(parent, child) != mul(child, parent)
    assert noncommuting
    # Check the exclusive increment for genuinely noncommuting effects at
    # several N, with the exact allowed slack 1/sqrt(2N+1) rounded up.
    for old, new in product((p0, p1, zeroth), repeat=2):
        r0 = binom_filter(old, 4, 1)
        before = sub(identity, mul(r0, r0))
        after = sub(identity, powers(binom_filter(new, 4, 2), 2))
        d = times(r0, after, r0)
        for n, a in [(2, F(1, 2)), (4, F(1, 3)), (12, F(1, 5))]:
            assert F(1, 2*n+1) <= a*a
            new_hit = times(r0, sub(identity, powers(sub(identity, d), 2*n)), r0)
            total = add(before, new_hit)
            assert psd(new_hit) and psd(sub(identity, total))
            assert psd(sub(add(total, scale(a, identity)), after))
    # Pointwise joint-outcome check underlying the threshold telescoping.
    for count in range(2, 7):
        for outcomes in product(range(3), repeat=count):
            first, second = outcomes.count(1), outcomes.count(2)
            for k in range(count):
                for t in range(count-k):
                    if first+second >= k+t+1:
                        assert first >= k+1 or second >= t+1


def rejected(check, reason):
    """Count only the intended failed assertion in a negative control."""
    try:
        check()
    except AssertionError as failure:
        if failure.args != (reason,):
            raise
        return True
    return False


def check_paths(batch, stop):
    q = len(batch)
    todo, terminals = [()], []
    while todo:
        v = todo.pop()
        d = len(v)
        active = {i for i in range(q) if batch[i][:d] == v}
        if stop(d, active):
            terminals.extend((i, v) for i in active)
            continue
        assert d < 3
        partition = [set(), set()]
        for i in active:
            partition[batch[i][d]].add(i)
        assert partition[0].isdisjoint(partition[1]) and set.union(*partition) == active
        for j in range(2):
            extended = v+(j,)
            assert partition[j] == {i for i in range(q) if batch[i][:d+1] == extended}
            for i in range(q):
                first = next((a+1 for a in range(d+1) if batch[i][a] != extended[a]), d+1)
                original = next((a+1 for a in range(d) if batch[i][a] != v[a]), d)
                assert first == (d+1 if i in active else original)
            todo.append(extended)

    assert sorted(i for i, _ in terminals) == list(range(q))
    # Count all nonempty prefixes directly, without any stopping decisions.
    counts = Counter(tag[:d] for tag in batch for d in (1, 2, 3))
    for i, prefix in terminals:
        assert len(prefix) >= 1, "empty terminal"
        assert counts[prefix] == 1, "shared terminal"
        tag = batch[i]
        shortest = next(tag[:d] for d in (1, 2, 3) if counts[tag[:d]] == 1)
        assert prefix == shortest, "nonminimal terminal"


def test_paths():
    tags = list(product(range(2), repeat=3))
    for q, expected in ((1, (8, 8, 0)), (2, (56, 0, 24)), (3, (336, 0, 336))):
        batches = empty = shared = 0
        for batch in permutations(tags, q):
            batches += 1
            check_paths(batch, lambda d, active: d and len(active) <= 1)
            empty += rejected(lambda: check_paths(batch, lambda d, active: len(active) <= 1),
                              "empty terminal")
            shared += rejected(lambda: check_paths(batch, lambda d, active: d and len(active) <= 2),
                               "shared terminal")
        assert (batches, empty, shared) == expected
        collisions = len(tags)**q - batches
        assert collisions*len(tags) <= comb(q, 2)*len(tags)**q


def test_hankel():
    # Enumerate a complete complex block family, using integral real/imaginary
    # components for the covariance. Low bits are the prefix coordinates.
    ell, s = 2, 1
    n = ell+s
    size = 1 << n
    phases = ((1, 0), (0, 1), (-1, 0), (0, -1))
    pairs = [(i, j) for i in range(size) for j in range(size) if i != j]
    def hmul(seed, x, rows):
        return sum(parity((seed >> k) & x) << k for k in range(rows))
    for j in range(1, size):
        assert Counter(hmul(d, j, n) for d in range(1 << (2*n-1))) == Counter({i: 1 << (n-1) for i in range(size)})
    means = Counter()
    real, imag = Counter(), Counter()
    keys = 0
    for w, a, d in product(range(1 << ell), range(1 << (n-1)), range(1 << (2*n-1))):
        keys += 1
        f = [sum(((d >> (i+j)) & 1)*xi*xj for i, xi in enumerate(bits(y, n))
                 for j, xj in enumerate(bits(y, n))) % 4 for y in range(size)]
        msg = 2
        nz = []
        for y, z in pairs:
            delta = y ^ z
            u = delta & ((1 << ell)-1)
            v = delta >> ell
            assert (f[z]-f[y]-f[delta]-2*parity(y & hmul(d, delta, n))) % 4 == 0
            # Average of the two suffix characters equals the indicator form.
            chars = sum((-1)**parity(delta & ((msg ^ w ^ hmul(a, t, ell)) | (t << ell)))
                        for t in range(1 << s))
            assert chars == (1 << s)*((-1)**parity(u & (msg ^ w)))*int(hmul(a, u, s) == v)
            if chars:
                phase = (f[z]-f[y]+2*int(chars < 0)) % 4
                nz.append(((y, z), phase))
                means[y, z, 0] += phases[phase][0]
                means[y, z, 1] += phases[phase][1]
        for p, u in nz:
            for q, v in nz:
                x, y = phases[(u-v) % 4]
                real[p, q] += x
                imag[p, q] += y
    assert keys == 1 << (ell+3*n-2)
    assert not any(means.values()) and not any(imag.values())
    for p, q in product(pairs, repeat=2):
        assert real[p, q] == keys//(1 << s)*int(p == q and (p[0] ^ p[1]) % (1 << ell) != 0)


def test_shared_reference():
    # Two distinct commuting receiver actions; each centered term also acts on
    # the SAME 4-dimensional reference. The marginal matrices do not commute.
    i = eye(2)
    x, z = ((0, 1), (1, 0)), ((1, 0), (0, -1))
    skew = ((0, -1), (1, 0))
    ref = [kron(a, b) for a, b in product((i, x, z), repeat=2) if a != i or b != i]
    ref.append(kron(skew, skew))
    for a, b in product(ref, repeat=2):
        assert mul(a, a) == eye(4)
        assert dot(sum(a, ()), sum(b, ())) == 4*(a == b)
    aux = (x, z, scale(F(1, 5), ((3, 4), (4, -3))))
    u = avg(kron(r, kron(aux[j % 3], i)) for j, r in enumerate(ref))
    v = avg(kron(r, kron(i, aux[(j*j+2) % 3])) for j, r in enumerate(ref))
    assert mul(u, v) != mul(v, u)
    beta = F(4, len(ref))
    for a in (u, v):
        squared = mul(a, a)
        reduced = add(*(mat(row[4*j:4*j+4] for row in squared[4*j:4*j+4]) for j in range(4)))
        assert reduced == scale(beta, eye(4))
    assert psd(sub(scale(beta**2, eye(16)), times(v, u, u, v)))


def batch_shape(lam, seed, m):
    n0 = seed+lam
    depth = lam.bit_length()
    n = (n0+depth*lam)*(seed+1)+lam
    ell = min(lam, m)
    return depth, n, 2*(m-ell)


def check_batch_shape(lam, seed, m, depth, n, payload):
    # Minimal field for all prefix lengths 0,...,lambda. Grow the ordinary
    # input list one layer at a time and parse the two tail slots.
    assert depth >= 1 and (1 << (depth-1)) <= lam < (1 << depth), "prefix width"
    labels = seed+lam
    for _ in range(depth):
        labels += lam
    assert n == labels + labels*seed + lam, "block width"
    tail, remainder = divmod(payload, 2)
    assert remainder == 0 and tail == max(0, m-lam), "payload width"


def toy_batch_fields(lam, seed, c0, m):
    # Toy top h_i = (u_i AND r_i) XOR z_i. Count cells by port tuples,
    # including all four displayed slots even when a wire occurs twice.
    g = seed+1
    fields = Counter()
    def gate(ports, width):
        for _ in product((0, 1), repeat=len(ports)):
            fields["cells"] += width

    def selector():
        for _ in (0, 1):
            for _ in range(g):
                fields["selectors"] += c0

    for i in range(lam):
        selector()
        gate((("u", i), ("r", i)), g)
        gate((("and", i), ("z", i)), g)
    for i in range(lam+g):
        gate((0, i if i < lam else 0), 1)
    labels = seed+lam
    for _ in format(lam, "b"):
        fields["prefix"] += 1
        fields["tag"] += len(format(lam-1, "b"))
        inputs = labels+lam
        for row in range(labels):
            selector()  # affine offset
            for j in range(inputs):
                selector()
                gate((("y", j), ("M", row, j)), g)
                gate((("partial", row, j), ("and", row, j)), g)
            gate((row,), g)
        labels = inputs

    # One slot bit and one seed per ordinary label, then a private suffix.
    L = sum(g for _ in range(labels))
    n = L+lam
    fields["qubits"] = n
    def diagonals(rows, cols):
        return len({i+j for i in range(rows) for j in range(cols)})
    key_bits = L + diagonals(lam, L) + diagonals(n, n)
    for _ in range(key_bits):
        for _ in (0, 1):
            fields["header"] += c0
    for _ in ("masked", "filler"):
        fields["payload"] += len(range(lam, m))
    return fields


def test_batch_parameters():
    # Fixed-format correctness and stretch, including the error-support bits.
    for lam in list(range(2, 100)) + [127, 128, 129, 255, 256, 257, 2**12, 2**16]:
        w = 10*lam.bit_length()
        modulus = 1 << w
        rows = 2*((lam+1)*w+2*lam)
        b = (2*lam*lam).bit_length()
        seed = rows*lam*w + lam*w + rows*b + 2*lam
        assert 4*rows*lam**2 < modulus
        assert rows - (lam+1)*w >= 4*lam
        assert rows*(lam+1)*w > seed >= lam
        for m in (1, lam-1, lam, lam+1, lam**3):
            check_batch_shape(lam, seed, m, *batch_shape(lam, seed, m))

    # Compare each field of the simultaneous layout with explicit enumeration.
    # Each positive-depth row uses n_d ANDs, n_d XORs and a unary terminal.
    for lam, seed, c0 in ((2, 3, 5), (3, 4, 7), (4, 4, 9)):
        g = seed+1
        for m in (1, lam, lam+1, lam+5):
            depth, n, payload = batch_shape(lam, seed, m)
            key = n-lam+3*n-2
            cells = 8*lam*g + 4*(lam+g)
            selectors = lam
            for d in range(1, depth+1):
                nd = seed+(d+1)*lam
                cells += (nd-lam)*(8*nd+2)*g
                selectors += (nd-lam)*(nd+1)
            fields = toy_batch_fields(lam, seed, c0, m)
            assert fields == dict(prefix=depth, tag=depth*(lam-1).bit_length(),
                                  qubits=n, header=2*key*c0, payload=payload,
                                  cells=cells, selectors=2*selectors*g*c0)
        # A nonempty tail is essential for the one-slot control.
        m = lam+6
        depth, n, payload = batch_shape(lam, seed, m)
        def check(d, width, size):
            check_batch_shape(lam, seed, m, d, width, size)
        assert rejected(lambda: check(0, n, payload), "prefix width")
        assert rejected(lambda: check(depth, seed+lam+1, payload), "block width")
        assert rejected(lambda: check(depth, n, payload//2), "payload width")

    for c, h in product(range(1, 11), repeat=2):
        depth = 2*c+h+4
        exp = 4*(depth+c+h+5)
        precision = 2*exp+2*c+2*h+10
        assert 2*c-depth < -h
        assert 2*(depth+c)+1-exp < -2*h
        assert c+exp-precision < -h
    # k absorbs the potentially exponential c^(-M) in the analytic estimate.
    for lam, t in product((3, 7, 64, 513), (5, 9, 18)):
        M = 2*lam*(1 << t)
        k = lam+M*(1+t)
        Tmin = 16*(M+k)**2*(1 << (2*t))
        T = 1 << (Tmin-1).bit_length()
        assert Tmin <= T < 2*Tmin
        # Bound sigma by (k+2) 2^(-4k) and include the full prefactor
        # 2 K M^3 tau^(-M). Compare exponents without huge powers of two.
        K = lam << (2*t)
        assert (2*K*M**3*(k+2)).bit_length() + M*t + lam <= 4*k


def check_local_dilation():
    """A two-dimensional port with a cyclic five-dimensional environment."""
    # The device shifts the environment by the port bit. Starting at 0,
    # the two-step span has coordinates 0, 1, -1. Close the shift within
    # this span by sending 1 to -1. The two full actions differ there.
    def shift(d):
        return mat([int(b == a and y == (x+a) % d)
                    for a in range(2) for x in range(d)]
                   for b in range(2) for y in range(d))

    embedding = mat([int(i == j) for j in (0, 1, 4)] for i in range(5))
    include = kron(eye(2), embedding)
    large, small = shift(5), shift(3)
    assert mul(tr(large), large) == eye(10)
    assert mul(tr(small), small) == eye(6)
    assert mul(large, include) != mul(include, small)
    # Add a memory qubit. Check the compressed column for every matrix
    # unit between the forward and adjoint calls, including off-diagonals.
    def column(u, d, middle):
        clean = kron(eye(4), col(1, *([0]*(d-1))))
        joint = kron(eye(2), u)
        return times(tr(joint), kron(middle, eye(d)), joint, clean)

    for i, j in product(range(4), repeat=2):
        unit = mat([int(i == r and j == c) for c in range(4)] for r in range(4))
        assert column(large, 5, unit) == mul(kron(eye(4), embedding), column(small, 3, unit))

    # A nonproduct correct projection and the one-site map T(Y).
    p = proj(col(F(3, 5), 0, 0, F(4, 5)))
    a, b = column(large, 5, p), column(small, 3, p)
    for y in (eye(4), p, kron(X, Z), kron(B, X)):
        assert times(tr(a), kron(y, eye(5)), a) == times(tr(b), kron(y, eye(3)), b)


def check_list_moment():
    """Compare a fourth trace moment with the surviving index words."""
    population = (proj(col(1, 0)), proj(col(F(3, 5), F(4, 5))), scale(F(1, 3), eye(2)))
    assert mul(*population[:2]) != mul(*population[:2][::-1])
    center = avg(population)
    h, k = 3, 2
    samples = list(product([sub(x, center) for x in population], repeat=h))
    moment = avg(powers(avg(sample), 2*k) for sample in samples)
    terms = []
    for word in product(range(h), repeat=2*k):
        term = avg(times(*(sample[i] for i in word)) for sample in samples)
        if any(word.count(i) == 1 for i in set(word)):
            assert term == scale(0, eye(2))
        else:
            terms.append(term)
    assert moment == scale(F(1, h**(2*k)), add(*terms))
    assert psd(moment) and 0 < trace(moment) <= F(2*(k+1)*k**(2*k), h**k)


def test_interface():
    # Exactly the upper score, not a coupling of all symbols at once.
    hist = [(i, j, 5-i-j) for i in range(6) for j in range(6-i)]
    for h in hist:
        assert sum(n >= k for n in h for k in range(1, 6)) == 5
    for rows in product(hist, repeat=3):
        for a in range(3):
            val = sum(all(r[a] >= k for r in rows) for k in range(1, 6))
            assert val == min(r[a] for r in rows)
    check_local_dilation()
    check_list_moment()
    # Check the noncommuting Chebyshev difference formula from section 11.3.
    X = ((1, 0), (0, -1))
    Y = scale(F(1, 5), ((3, 4), (4, -3)))
    assert mul(X, Y) != mul(Y, X)
    def polys(x, factor):
        vals = [eye(2), scale(factor, x)]
        for _ in range(10):
            vals.append(sub(scale(2, mul(x, vals[-1])), vals[-2]))
        return vals
    tx, ty, ux = polys(X, 1), polys(Y, 1), polys(X, 2)
    delta = sub(X, Y)
    for j in range(1, 12):
        ans = mul(ux[j-1], delta)
        for r in range(1, j):
            ans = add(ans, scale(2, times(ux[j-1-r], delta, ty[r])))
        assert sub(tx[j], ty[j]) == ans


def verify_recovery():
    tests = [
        ("Bernstein filters and the two-reflection angle", test_filters),
        ("Normalized walk, clean dilation and harmonic split", test_walk),
        ("Conditioned panel moments and word expansion", test_panel),
        ("Offset, payload and header distributions", test_root_laws),
        ("Erased gates, repeated ports and affine layers", test_erased_gate),
        ("Zeroth event and noncommuting increments", test_count),
        ("Shortest nonempty terminals in 400 ordered batches and both stopping controls", test_paths),
        ("Ordered Hankel covariance for a complete block family", test_hankel),
        ("Shared-reference product bound", test_shared_reference),
        ("Simultaneous toy fields, width controls and error exponents", test_batch_parameters),
        ("Thresholds, port dilation, list moments and the Chebyshev recurrence", test_interface),
    ]
    for description, test in tests:
        test()
        print("PASS", description, flush=True)
    print("Common recovery and interfaces passed %d/%d checks." % (len(tests), len(tests)))


# Compact single-challenge encryption

def ceil_div(x, y):
    return (x + y - 1) // y


def parity(x):
    return bin(x).count("1") & 1


def sign(x):
    return 1 - 2 * x


@lru_cache(None)
def parameters(n):
    assert n >= 4
    w = (n - 1).bit_length()
    a, c, s = 12 * w, 2 * w + 2, 2 * n + 1
    q, p0, block = 1 << a, 4 * n, a * n
    ell = n * a + p0 * c + 2 * n
    g = p0 * a - ell
    t = ell + 1
    h = 2 * s * t + t * (t + 1) // 2
    rows = (n + 2 * block) * a + 2 * n
    blocks = ceil_div(h, block)
    overhead = blocks * n * a + 4 * h + t + s
    assert q >= n**12 and 2 * n * n + 1 <= (1 << c)
    assert ell == (20 * w + 10) * n and g == (28 * w - 10) * n > 0
    assert rows == n * (288 * w * w + 12 * w + 2) <= 302 * n * w * w
    assert 8 * rows * n * n <= 8 * 302 * n**5 < q
    # Largest block length allowed by the extraction budget.
    assert (rows - n*a - 2*n) // (2*a) == block
    assert overhead <= 5 * h + n * a + t + s
    # beta = D/K, excess = sqrt(beta)/2.
    if n <= 300:
        assert F(2 << s, 1 << (2 * s)) == F(1, 1 << (2 * n))
    for xi in (F(1, 100), F(1, 10), F(1, 4), F(2, 5)):
        threshold = (1 - 2 * xi) * overhead / (4 * xi)
        m = ceil_div(threshold.numerator, threshold.denominator)
        assert F(m, 2 * m + overhead) >= F(1, 2) - xi
        assert F(m - 1, 2 * (m - 1) + overhead) < F(1, 2) - xi
    return a, c, ell, g, overhead, t + s


def check_parameters():
    ns = sorted(set(range(4, 301)) | {
        (1 << j) + delta for j in range(3, 28) for delta in (-1, 0, 1)
    })
    for n in ns:
        parameters(n)
    _, _, _, _, overhead, quantum = parameters(4)
    print(f"Parameters: {len(ns)} dimensions, four rate thresholds each. "
          f"n=4 gives H={overhead}, quantum={quantum}.")


def check_key_list():
    # Hit the length boundaries at which the selected native dimension changes.
    tested = 0
    for security in (4, 5, 7, 8, 15, 16, 32, 70, 1023, 1024, 1025):
        dims = [1 << i for i in range(2, security.bit_length())]

        assert dims[0] == 4 and dims[-1] <= security < 2*dims[-1]

        def choose(m):
            return max((n for n in dims if n**3 <= m), default=dims[0])

        sample_lengths = sorted({1, 2, security**4} |
                                {n**3 + delta for n in dims for delta in (-1, 0, 1)})
        last = 0
        for m in sample_lengths:
            n = choose(m)
            assert n in dims and (n == 4 or n**3 <= m)
            assert (2 * n)**3 >= min(security**3, m)
            wire = 2 * m + parameters(n)[4]
            assert wire > last
            last = wire
            possible = []
            for i in dims:
                slots = wire - parameters(i)[4]
                if slots > 0 and slots % 2 == 0 and choose(slots // 2) == i:
                    possible.append(slots // 2)
            assert possible == [m]
            tested += 1
    # Verify the signed-abort decomposition and independent sign weighting.
    prob = (F(1, 6), F(1, 3), F(1, 2))
    win = (F(1, 5), F(2, 3), F(7, 9))
    half = F(1, 2)
    # Enumerate the selected branch and the fair off-branch answer.
    gaps = [sum(p*((w if i == j else half)-half)
                for i, (p, w) in enumerate(zip(prob, win))) for j in range(len(prob))]
    assert gaps == [F(-1, 20), F(1, 18), F(5, 36)]
    for a, b in product(prob + win, repeat=2):
        def weighted(x):
            # Draw the sign samples independently of the test bit.
            total = F(0)
            for left, right, bit in product((0, 1), repeat=3):
                weight = (1-a, a)[left]*(1-b, b)[right]*(1-x, x)[bit]
                total += weight*(half if left == right else int(bit == left))
            return total
        assert weighted(a) - weighted(b) == (a - b)**2
    print(f"Key list: {tested} length inversions and exact signed-gap identities.")


def draw_grid(weights, length, bits, tape):
    """Exact product quantile on a dyadic grid, using conditional intervals."""
    total = sum(weights)
    top, bottom = tape, 1 << bits
    assert 0 <= top < bottom and min(weights) > 0
    result = []
    for _ in range(length):
        x = top * total
        left = 0
        for j, weight in enumerate(weights):
            if x < (left + weight) * bottom:
                result.append(j)
                top, bottom = x - left * bottom, weight * bottom
                assert 0 <= top < bottom
                break
            left += weight
        else:
            raise AssertionError("grid endpoint missing")
    return tuple(result)


@lru_cache(None)
def gaussian_weights(n):
    """Positive-series weights for the packed scheme, all with a common denominator."""
    values = []
    for j in range(n * n + 1):
        x, term, acc = F(j * j, 2 * n * n), F(1), F(1)
        for i in range(1, 16 * n * n):
            term = term * x / i
            acc += term
        values.append(1 / acc)
    den = lcm(*(v.denominator for v in values))
    small = [int(den * v) for v in values]
    assert all(F(b, den) == a for a, b in zip(values, small))
    assert all(a > b for a, b in zip(small, small[1:]))
    return tuple(small[:0:-1] + small)


def product_weight(weights, vec):
    ans = 1
    for i in vec:
        ans *= weights[i]
    return ans


def check_sampler_and_stream():
    # Compare the fast recursive interval selection with every explicit interval.
    weights, length, bits = (1, 4, 2), 3, 10
    grid = 1 << bits
    den = sum(weights)**length
    counts = Counter(draw_grid(weights, length, bits, j) for j in range(grid))
    error = F(0)
    offset = 0
    for vec in product(range(len(weights)), repeat=length):
        weight = product_weight(weights, vec)
        expected = ceil_div(grid * (offset + weight), den) - ceil_div(grid * offset, den)
        assert counts[vec] == expected
        error += abs(F(weight, den) - F(expected, grid))
        offset += weight
    assert offset == den and 0 < error / 2 <= F(1, 16)

    # One actual n=4 deterministic stream with an arbitrary fixed public matrix.
    # These tests concern functional consistency, never pseudorandomness.
    n = 4
    a, c, ell, g, _, _ = parameters(n)
    q, p0 = 1 << a, 4 * n
    weights_n = gaussian_weights(n)
    assert len(weights_n) == 2 * n**2 + 1 and weights_n == weights_n[::-1]
    matrix = [[(23 * i + 7 * j + 1)**3 % q for j in range(n)] for i in range(p0)]

    @lru_cache(None)
    def step(seed):
        assert 0 <= seed < (1 << ell)
        length_e = p0 * c + 2 * n
        v = [(seed >> (length_e + (n - 1 - j) * a)) % q for j in range(n)]
        errs = draw_grid(weights_n, p0, length_e, seed % (1 << length_e))
        out = 0
        for row, e in zip(matrix, errs):
            e -= n * n
            assert -n**2 <= e <= n**2
            residue = (sum(x * y for x, y in zip(row, v)) + e) % q
            out = (out << a) + residue
        return out >> g, out % (1 << g)

    def stream(seed, m):
        value = 0
        for _ in range(ceil_div(m, g)):
            seed, bits_out = step(seed)
            value = (value << g) + bits_out
        return value >> ((-m) % g)

    seed = ((1 << ell) - 1) // 7
    long = stream(seed, g + 11)
    assert long >> 11 == stream(seed, g)
    assert long >> 12 == stream(seed, g - 1)
    print(f"Sampler: {grid} grid points, {len(weights)**length} exact interval counts, TV={error / 2}. "
          f"Rational Gaussian and stream prefix at n={n}.")


def tv_counts(left, right):
    a, b = sum(left.values()), sum(right.values())
    return sum(abs(F(left[k], a) - F(right[k], b)) for k in set(left) | set(right)) / 2


def check_slots():
    # Nonuniform toy pad, including seed collisions. No PRG assumption in the check.
    pads = (0, 2, 5, 5)
    dist = tv_counts(Counter(pads), Counter(range(8)))
    cases = 0
    for x0, x1, b in product(range(8), range(8), range(2)):
        x = x0, x1
        real, changed, programmed = Counter(), Counter(), Counter()
        for j, z in product(range(2), range(4)):
            slots = [0, 0]
            slots[j] = x[b] ^ pads[z]
            for filler in range(8):
                slots[1 - j] = filler
                real[(j, z, *slots)] += 1
            for other in range(4):
                slots[1 - j] = x[1 - b] ^ pads[other]
                changed[(j, z, *slots)] += 1
        for r, z0, z1 in product(range(2), range(4), range(4)):
            seeds = z0, z1
            slots = [x[i ^ r] ^ pads[seeds[i]] for i in range(2)]
            j = r ^ b
            programmed[(j, seeds[j], *slots)] += 1
        assert changed == programmed
        assert tv_counts(real, changed) == dist
        cases += 1
    print(f"Slots: {cases} pair/bit cases. Exact changed law and filler gap {dist}.")


def check_opening():
    for h in range(1, 6):
        keys = range(1 << h)
        mask = len(keys) - 1
        honest = Counter()
        delayed = Counter()
        for k, selector in product(keys, repeat=2):
            for step in range(h + 1):
                changed = (1 << step) - 1
                a, b = k ^ (selector & changed), k ^ ((mask ^ selector) & changed)
                assert ((a & (mask ^ selector)) | (b & selector)) == k
            honest[k, a, b, selector] += 1
        for k, r in product(keys, repeat=2):
            delayed[k, r, r ^ mask, k ^ r] += 1
        assert honest == delayed
        assert tv_counts(Counter(keys), Counter([0])) == 1 - F(1, 1 << h)
    tuples_tested = 0
    for h, q in product(range(1, 4), (2, 3)):
        keys = range(1 << h)
        for masks in product(keys, repeat=q):
            attainable = {tuple(r ^ sel for r in masks) for sel in keys}
            assert len(attainable) == len(keys)
            count = 0
            for targets in product(keys, repeat=q):
                compatible = len({x ^ r for x, r in zip(targets, masks)}) == 1
                assert compatible == (targets in attainable)
                count += compatible
                tuples_tested += 1
            assert F(count, len(keys)**q) == F(1, 1 << (h * (q - 1)))
    print(f"Opening: all selector hybrids through h=5, {tuples_tested} multi-open cases.")


def check_rounding():
    def rnd(x, q):
        return ((4 * (x % q) + q // 2) // q) % 4

    def decode(v, center, q):
        diff = (v * (q // 4) - center) % q
        assert min(diff, q - diff) != abs(diff - q // 2)
        return int(abs(diff - q // 2) < min(diff, q - diff))

    raw_cases = 0
    for q in (16, 32, 64, 128):
        for center, err, bit in product(range(q), range(1 - q // 8, q // 8), (0, 1)):
            val = center + err + bit * (q // 2)
            assert decode(rnd(val, q), center, q) == bit
            raw_cases += 1
    q = 64
    # Four public columns, one common subset r. Each individual subset is
    # enumerated on a toy 4-by-2 public matrix with known small errors.
    a = ((4, 23), (2, 41), (57, 18), (7, 9))
    secrets = ((2, 5), (9, 43), (13, 55), (34, 11))
    errors = ((1, 0, -1, 1), (0, 1, 1, -1), (-1, -1, -1, -1), (1, 1, 1, 1))

    def dot(v, w):
        return sum(x * y for x, y in zip(v, w)) % q

    public = [[(dot(row, v) + e) % q for row, e in zip(a, noise)]
              for v, noise in zip(secrets, errors)]
    packed = 0
    for r in product((0, 1), repeat=len(a)):
        u = [dot(col, r) for col in zip(*a)]
        for k, sel, flip in product(range(4), range(4), range(2)):
            result = 0
            for i in range(2):
                active = (sel >> i) & 1
                for j in range(2):
                    idx = 2 * i + j
                    val = ((k >> i) & 1) ^ (flip & (j ^ active))
                    v = rnd(dot(public[idx], r) + val * (q // 2), q)
                    decoded = decode(v, dot(secrets[idx], u), q)
                    assert decoded == val
                    if j == active:
                        result |= decoded << i
            assert result == k
            packed += 1
    print(f"Rounding: {raw_cases} residue/error/bit triples, {packed} packed headers.")


def subset_sums(column, q):
    out = [0]
    for coefficient in column:
        out += [(x + coefficient) % q for x in out]
    return out


def check_extraction(q, j, nrows):
    # Enumerate ALL unselected matrices for one fixed selected view F(r).
    # Its first component is the raw common public value A^T r.
    assert j in (1, 2)
    R = 1 << nrows
    outputs = q**j
    public = [(2 * i + 1) % q for i in range(nrows)]
    selected = [[(public[i] * (l + 1) + int(i == l)) % q for i in range(nrows)]
                for l in range(j)]
    view = list(zip(*(subset_sums(col, q) for col in [public] + selected)))
    ids = {x: i for i, x in enumerate(sorted(set(view)))}
    fiber = [ids[x] for x in view]
    size = Counter(fiber)
    assert len(size) <= q**(j + 1)
    sums = [subset_sums(c, q) for c in product(range(q), repeat=nrows)]
    collision, absolute, total = 0, 0, 0
    for cols in product(sums, repeat=j):
        counts = [0] * (len(size) * outputs)
        if j == 1:
            for i, v in enumerate(cols[0]):
                counts[fiber[i] * outputs + v] += 1
        else:
            for i, (v, w) in enumerate(zip(*cols)):
                counts[fiber[i] * outputs + v * q + w] += 1
        total += 1
        collision += sum(x * x for x in counts)
        absolute += sum(abs(x * outputs - size[i // outputs]) for i, x in enumerate(counts))
    assert total == outputs**nrows
    assert F(collision, total) == R + F(sum(v * v for v in size.values()) - R, outputs)
    distance = F(absolute, 2 * R * outputs * total)
    assert distance**2 <= F(len(size) * outputs, 4 * R) <= F(q**(1 + 2 * j), 4 * R)
    print(f"Extraction: Q={q}, j={j}, N={nrows}, {total} matrices, exact TV={distance}.")


def linear_table(cols):
    result = [0]
    for image in cols:
        result += [x ^ image for x in result]
    return tuple(result)


@lru_cache(None)
def shifts(t, s):
    return tuple(linear_table(c) for c in product(range(1 << s), repeat=t))


@lru_cache(None)
def poly_tables(t):
    # Truth tables of Boolean degree <=2 polynomials with zero constant.
    masks = [1 << j for j in range(t)]
    masks += [(1 << i) ^ (1 << j) for j in range(t) for i in range(j)]
    monomials = [sum(int((u & m) == m) << u for u in range(1 << t)) for m in masks]
    tables = [tuple((p >> u) & 1 for u in range(1 << t))
              for p in linear_table(monomials)]
    assert len(set(tables)) == (1 << (t * (t + 1) // 2))
    return tuple(tables)


def pair_map(t, delta):
    # Put j in the least significant bit of a coordinate index.
    pivot = delta & -delta
    cols = [pivot] + [e ^ (pivot if (e & delta) else 0)
                      for e in (1 << i for i in range(t)) if e != pivot]
    p = linear_table(cols)
    assert len(set(p)) == len(p)
    assert all(parity(y & delta) == i % 2 for i, y in enumerate(p))
    return p


def check_conditioning(t, s):
    # For each ordered pair, verify the entire bijection of key fibers as
    # well as the position and sign of every basis amplitude of the isometry.
    d, length = 1 << s, 1 << t
    binary = [parity(x) for x in range(max(d, length))]
    table = shifts(t, s)
    quad = poly_tables(t)
    h = 2 * s * t + t * (t + 1) // 2
    total, amplitudes = 0, 0
    allowed_gamma = set(shifts(t - 1, 1))
    allowed_f0 = set(poly_tables(t - 1))
    for delta in range(1, length):
        p = pair_map(t, delta)
        for u0 in range(length):
            seen = defaultdict(set)
            for a, b in product(table, repeat=2):
                v, w = a[p[1]], b[p[1]]
                a0, b0 = tuple(a[y] for y in p[::2]), tuple(b[y] for y in p[::2])
                polar = tuple(parity(x & v) for x in b0)
                for f in quad:
                    data = tuple(f[y] ^ binary[u0 & y] for y in p)
                    f0, tau = data[::2], data[1]
                    gamma = tuple(data[2*z] ^ data[2*z + 1] ^ tau ^ polar[z]
                                  for z in range(length // 2))
                    assert f0 in allowed_f0 and gamma in allowed_gamma
                    cond = a0, b0, f0, gamma
                    seen[cond].add((v, w, tau))
                    total += 1
                    for coord, y in enumerate(p):
                        z, j = divmod(coord, 2)
                        for r in range(d):
                            mid = r ^ (j * v)
                            assert (r ^ a[y]) == (mid ^ a0[z])
                            raw = f[y] ^ binary[b[y] & r]
                            reduced = f0[z] ^ (j * (gamma[z] ^ tau ^ binary[w & r]))
                            reduced ^= binary[b0[z] & mid]
                            assert raw ^ binary[u0 & y] == reduced
                            assert raw ^ binary[(u0 ^ delta) & y] == reduced ^ j
                            amplitudes += 2
            assert len(seen) * 2 * d * d == (1 << h)
            assert all(len(vals) == 2 * d * d for vals in seen.values())
    assert total == length * (length - 1) * (1 << h)
    print(f"Conditioning: t={t}, s={s}, {total} ordered-pair/key cases, "
          f"{amplitudes} signed amplitudes.")


def check_inner_average():
    t, s = 2, 1
    d, length = 1 << s, 1 << t
    dim = length * d
    # Columns are scaled by sqrt(length). All inner products are integers.
    cumulative = [[[0] * dim for _ in range(dim)] for _ in range(length)]
    densities = {}
    count = 0
    for a, b, f in product(shifts(t, s), shifts(t, s), poly_tables(t)):
        count += 1
        columns = []
        for u, z in product(range(length), range(d)):
            col = [0] * dim
            for y in range(length):
                col[y * d + (z ^ a[y])] = sign(f[y] ^ parity(u & y) ^ parity(b[y] & z))
            assert sum(x * x for x in col) == length
            assert all(sum(x * y for x, y in zip(col, other)) == 0 for other in columns)
            columns.append(col)
            for i, x in enumerate(col):
                for j, y in enumerate(col):
                    cumulative[u][i][j] += x * y
        assert len(columns) == dim
        # Densities multiplied by dim. The decoder compares against all
        # mutually orthogonal projectors in this particular key's basis.
        for u in range(length):
            batch = columns[d * u:d * (u + 1)]
            densities[count - 1, u] = tuple(sum(v[i] * v[j] for v in batch)
                                             for i in range(dim) for j in range(dim))
    assert all(cumulative[u][i][j] == count * int(i == j)
               for u, i, j in product(range(length), range(dim), range(dim)))
    print(f"Inner isometry and secrecy: all {count} keys for t=2, s=1.")
    return densities


def check_complete_toy(states):
    """Couple both programmed slots to a rounded complementary header and the Pauli isometry.

    Fixed public data, t=2, s=1, h=7, three binary subset coins, Q=64.
    The one-bit seed uses a toy deterministic stream. Only the last hybrid
    is under test here. These small sizes are not cryptographic parameters.
    """
    q, a, h = 64, (3, 31, 14), 7
    keys = range(1 << h)
    both = (1 << h) - 1
    secret = [(13 * j + 11) % q for j in range(2 * h)]
    pub = [tuple((x * v + (i + 2 * j) % 3 - 1) % q for i, x in enumerate(a))
           for j, v in enumerate(secret)]
    # Verify the token decoder POVM against every ciphertext density.
    for k, u, v in product(keys, range(4), range(4)):
        tr = sum(x * y for x, y in zip(states[k, u], states[k, v]))
        assert tr == 32 * (u == v)
    programmed = []
    messages = (3, 6)
    pad = (1, 7)
    for orient, z0, z1 in product(range(2), repeat=3):
        seeds = z0, z1
        slots = tuple(messages[j ^ orient] ^ pad[seeds[j]] for j in range(2))
        tokens = tuple(2 * (b ^ orient) + seeds[b ^ orient] for b in range(2))
        programmed.append((slots, tokens))
    cases = 0
    for mask in keys:
        # At fixed mask the selector runs over all keys, so the corresponding
        # inner densities are summed in precisely the release-induced order.
        marginal = []
        for u in range(4):
            rows = [states[mask ^ sel, u] for sel in keys]
            marginal.append(tuple(map(sum, zip(*rows))))
        for slots, tokens in programmed:
            assert marginal[tokens[0]] == marginal[tokens[1]]
            for b, u in enumerate(tokens):
                j, z = divmod(u, 2)
                assert slots[j] ^ pad[z] == messages[b]
        for r in product((0, 1), repeat=3):
            header_u = sum(x * y for x, y in zip(a, r)) % q
            # Decode each of the two branches with its own private column.
            recovered = [0, 0]
            for i, j in product(range(h), range(2)):
                idx = 2 * i + j
                bit = ((mask >> i) & 1) ^ j
                val = sum(x * y for x, y in zip(pub[idx], r)) + (q // 2) * bit
                code = ((val + q // 8) // (q // 4)) % 4
                residue = (code * (q // 4) - secret[idx] * header_u) % q
                assert residue not in (q // 4, 3 * q // 4)
                recovered[j] |= int(q // 4 < residue < 3 * q // 4) << i
            for sel in keys:
                k = (recovered[0] & (sel ^ both)) | (recovered[1] & sel)
                assert k == mask ^ sel
                cases += 1
    print(f"Combined toy: {cases} packed mask/subset/release cases, "
          f"{len(programmed)} slot assignments and identical pre-release densities.")


def matmul(a, b):
    cols = list(zip(*b))
    rows = []
    for row in a:
        nonzeros = [(i, x) for i, x in enumerate(row) if x]
        rows.append([sum(x * col[i] for i, x in nonzeros) for col in cols])
    return rows


def positive_definite(m):
    """Fraction-free elimination with strict leading principal minors."""
    a = [row[:] for row in m]
    n = len(a)
    assert all(a[i][j] == a[j][i] for i in range(n) for j in range(i))
    previous = 1
    for i in range(n):
        pivot = a[i][i]
        if pivot <= 0:
            return False
        for j in range(i + 1, n):
            for k in range(j, n):
                num = pivot * a[j][k] - a[j][i] * a[i][k]
                val, rem = divmod(num, previous)
                assert rem == 0
                a[j][k] = a[k][j] = val
        previous = pivot
    return True


def pauli_observable(v, w, d):
    # (row, sign) per column of the binary observable.
    # The upper-right block is the transpose, including skew signs.
    return ([(d + (x ^ v), sign(parity(x & w))) for x in range(d)]
            + [(x ^ v, sign(parity((x ^ v) & w))) for x in range(d)])


def check_operator():
    d = 8
    D, K = 2 * d, d**2
    obs = [pauli_observable(v, w, d) for v, w in product(range(d), repeat=2)]
    for i, u in enumerate(obs):
        assert all(j != k and u[j] == (k, x) for k, (j, x) in enumerate(u))
        for j, v in enumerate(obs):
            assert sum(x * y for (a, x), (b, y) in zip(u, v) if a == b) == D * (i == j)

    # Two noncommuting measurement choices per party, on independent qubits.
    size = 4 * D
    S, T, agreement = ([[0] * size for _ in range(size)] for _ in range(3))

    def local(x, code):
        return (x ^ 1, sign((code >> 1) & 1)) if code & 1 else (x, sign(x ^ ((code >> 1) & 1)))

    for i, observable in enumerate(obs):
        v, w = divmod(i, d)
        for k, (row, sig) in enumerate(observable):
            for b, c in product(range(2), repeat=2):
                b_out, b_sign = local(b, (v * w + 3 * v + 1 + (i == 0)) % 4)
                c_out, c_sign = local(c, (v + (w >> 1) + 2 * (v == w)) % 4)
                idx = 4 * k + 2 * b + c
                S[4 * row + 2 * b_out + c][idx] += sig * b_sign
                T[4 * row + 2 * b + c_out][idx] += sig * c_sign
                agreement[4 * k + 2 * b_out + c_out][idx] += b_sign * c_sign
    assert any(x for row in agreement for x in row)
    # All three integer matrices are scaled by K. beta=D/K=1/4.
    assert K == 4 * D
    win_slack = [[2 * K * (i == j) - S[i][j] - T[i][j] - agreement[i][j]
                  for j in range(size)] for i in range(size)]
    assert positive_definite(win_slack)
    left = S
    for power in range(3):
        product_mat = matmul(left, T)
        assert any(x for row in product_mat for x in row)
        gram = matmul(list(zip(*product_mat)), product_mat)
        bound = K**(2 + power) // 4
        assert positive_definite([[bound**2 * (i == j) - gram[i][j]
                                   for j in range(size)] for i in range(size)])
        left = matmul(left, agreement)
    print("Operator: 64 orthogonal observables, strict win slack and powers 0,1,2 "
          "for one pair of receiver families.")


def gf_mul(a, b, h):
    # Polynomial bases for F2, F4, F8.
    poly = {1: 0b11, 2: 0b111, 3: 0b1011}[h]
    out = 0
    while b:
        if b & 1:
            out ^= a
        b >>= 1
        a <<= 1
        if a & (1 << h):
            a ^= poly
    return out


def check_representation():
    for h, dim in ((1, 3), (2, 2), (2, 3), (3, 2)):
        k = 1 << h
        points = list(product(range(k), repeat=dim))
        lines = set()
        for x in points:
            for v in points:
                if not any(v):
                    continue
                line = tuple(sorted(tuple(a ^ gf_mul(j, b, h) for a, b in zip(x, v))
                                    for j in range(k)))
                assert len(set(line)) == k
                lines.add(line)
        covered = Counter((x, y) for line in lines for x in line for y in line if x != y)
        m = len(points)
        assert len(covered) == m * (m - 1) and set(covered.values()) == {1}
        assert len(lines) * k * (k - 1) == m * (m - 1)

    # A quantum example of the fidelity estimate with two noncommuting
    # projective decoders. R is a mixture of two x states, S = I - R.
    # In dimension 2 the squared root fidelity is then 4 det(R).
    p = [[F(1), F(0)], [F(0), F(0)]]
    u = (F(12, 13), F(5, 13))
    q = [[a * b for b in u] for a in u]
    assert matmul(p, q) != matmul(q, p)
    total = F(0)
    for e, f in product((p, q), repeat=2):
        total += sum(e[i][j] * ((i == j) - f[j][i]) for i, j in product(range(2), repeat=2))
    assert total == F(50, 169) < 1
    for r in range(17):
        weight = F(r, 16)
        rho = [[weight * p[i][j] + (1 - weight) * q[i][j] for j in range(2)] for i in range(2)]
        fidelity_sq = 4 * (rho[0][0] * rho[1][1] - rho[0][1] * rho[1][0])
        assert 0 <= fidelity_sq <= total
    print("Common-state bound: four affine spaces attain the sharp dimension, "
          "17 qubit mixtures satisfy the fidelity estimate.")


def verify_compact():
    check_parameters()
    check_key_list()
    check_sampler_and_stream()
    check_slots()
    check_opening()
    check_rounding()
    check_extraction(4, 1, 7)
    check_extraction(2, 2, 6)
    check_complete_toy(check_inner_average())
    for t, s in ((1, 1), (2, 1), (2, 2), (3, 1)):
        check_conditioning(t, s)
    check_operator()
    check_representation()
    print("Compact encryption passed all checks.")


# Affine comparisons, fresh calls and bounded quantum storage

def matrix_sum(*matrices):
    return tuple(tuple(map(sum, zip(*rows))) for rows in zip(*matrices))


def scaled(c, a):
    return tuple(tuple(c * x for x in row) for row in a)


def outer(x):
    return tuple(tuple(i * j for j in x) for i in x)


def trace(a):
    return sum(a[i][i] for i in range(len(a)))


def matrix_product(a, b):
    return tuple(tuple(sum(i*j for i, j in zip(row, col)) for col in zip(*b))
                 for row in a)


def pairing(a, b):
    return sum(x*y for u, v in zip(a, b) for x, y in zip(u, v))


def identity_matrix(n):
    return tuple(tuple(F(i == j) for j in range(n)) for i in range(n))


def det2(a):
    return a[0][0]*a[1][1] - a[0][1]*a[1][0]


def sqrt_lower(q):
    """Floor to 60 binary places. We only use the smaller right side in the two-ensemble estimate."""
    q = F(q)
    assert q >= 0
    r = F(isqrt((q.numerator << 120) // q.denominator), 1 << 60)
    assert r*r <= q < (r + F(1, 1 << 60))**2
    return r


def test_openings():
    # Dilate each key into a fresh pair of private coordinates.
    rng = Random(61231)
    dim, m, keys = 2, 4, 3
    ext = dim + keys*2
    projections, effects = {}, {}
    for k, v in enumerate(((1, 2, 3, 4), (2, -3, 1, 5), (4, 2, -1, 1))):
        u = matrix_sum(identity_matrix(m), scaled(F(-2, sum(t*t for t in v)), outer(v)))
        assert matrix_product(u, u) == identity_matrix(m)
        for x, row in enumerate(u):
            w = list(row[:2]) + [F(0)] * (ext - 2)
            w[2+2*k:4+2*k] = row[2:]
            projections[k, x] = outer(w)
            effects[k, x] = outer(w[:2])
        assert matrix_sum(*(effects[k, x] for x in range(m))) == identity_matrix(2)
    assert matrix_product(effects[0, 0], effects[1, 1]) != matrix_product(effects[1, 1], effects[0, 0])
    assert matrix_product(effects[0, 0], effects[0, 0]) != effects[0, 0]
    count, total = 0, F(0)
    for x, y in permutations(range(m), 2):
        t2 = F(0)
        for k, l in product(range(keys), repeat=2):
            norm2 = pairing(projections[k, x], projections[l, y])
            if k == l:
                assert norm2 == 0
            else:
                assert norm2 == pairing(effects[k, x], effects[l, y])
                t2 += norm2
        total += t2
        for _ in range(24):
            # Subnormalized up to a common scale. Neither sum need be close.
            r, s = [[outer((rng.randrange(-8, 9), rng.randrange(-8, 9)))
                     for _ in range(keys)] for _ in range(2)]
            for a in (r, s):
                a[0] = matrix_sum(a[0], outer((1, 2)))
            R, S = matrix_sum(*r), matrix_sum(*s)
            assert R != S
            diff = matrix_sum(R, scaled(-1, S))
            trmin = (abs(trace(diff)) if det2(diff) >= 0 else
                     sqrt_lower(trace(diff)**2 - 4*det2(diff)))
            gmin = F(trace(R) + trace(S) + trmin, 2)
            lhs = sum(pairing(effects[k, x], r[k]) + pairing(effects[k, y], s[k])
                      for k in range(keys))
            assert lhs <= (1 + sqrt_lower(t2))*gmin
            count += 1
    assert 0 < total <= dim*keys*(keys-1)
    # Equality in the two-ensemble estimate with a nontrivial angle. Other decoder outputs fail.
    p, q = outer((1, 0)), outer((F(3, 5), F(4, 5)))
    state = scaled(F(1, 5), outer((2, 1)))
    assert pairing(p, q) == F(9, 25)
    assert pairing(p, state) + pairing(q, state) == 1 + F(3, 5)
    # Two noncommuting pure marginals. The overlap term is necessary,
    # and even the resulting upper bound is strictly below total mass.
    other = scaled(F(1, 13), outer((3, 2)))
    assert matrix_product(state, other) != matrix_product(other, state)
    diff = matrix_sum(state, scaled(-1, other))
    assert trace(diff) == 0 and det2(diff) == -F(1, 65)
    score = pairing(p, state) + pairing(q, other)
    assert score == F(549, 325)
    # G = 1 + sqrt(-det(diff)), t = 3/5. Bracket G on both sides.
    lower = 1 + sqrt_lower(-det2(diff))
    upper = lower + F(1, 1 << 60)
    assert upper < score < F(8, 5)*lower <= F(8, 5)*upper < 2
    # With K=1 the decision bound can also be exact.
    r, s = ((4, 0), (0, 1)), ((1, 0), (0, 5))
    trace_norm = sum(abs(r[i][i] - s[i][i]) for i in range(2))
    assert r[0][0] + s[1][1] == F(trace(r) + trace(s) + trace_norm, 2)
    print(f'PASS {count} seeded unequal-ensemble cases, private dilations, two equalities and a strict overlap example')


def test_affine_lines():
    # F2 and F4 with modulus X^2+X+1; points are coordinate tuples.
    def mul(a, b):
        h = (a if b & 1 else 0) ^ (a << 1 if b & 2 else 0)
        return h ^ (7 if h & 4 else 0)
    for k, n in ((2, 4), (4, 2), (4, 3)):
        pts = list(product(range(k), repeat=n))
        lines = Counter()
        for x, y in permutations(pts, 2):
            line = tuple(sorted(tuple(i ^ mul(t, i ^ j) for i, j in zip(x, y))
                                for t in range(k)))
            assert len(set(line)) == k and x in line and y in line
            lines[line] += 1
        assert set(lines.values()) == {k*(k-1)}
        assert len(lines)*k*(k-1) == len(pts)*(len(pts)-1)
    print('PASS affine-line opening counts including 64 points over F4')


def test_scores():
    # All diagonal matrices. Each array index is (pair, input, release B, release C, answer).
    # The two messages are x and x^1. Decoder on input z returns z^key.
    bits = range(2)
    indices = list(product(bits, bits, bits, bits))
    rng = Random(771)
    useful = 0
    for case in range(35):
        table = {}
        for x, z, k, l in indices:
            common = F(rng.randint(-2, 2), 500)
            for ans in ('00', '01', '10', '11'):
                value = F(0)
                if z == x and (k, l) == (0, 1) and ans in ('00', '11'):
                    value = F(1, 2)
                if z == x and (k, l) == (1, 0):
                    value = -F({'00': 2, '11': 3, '10': 0, '01': 1}[ans], 100)
                if case:
                    value += F(rng.randint(-case, case), 10000)
                table[x, z, k, l, ans] = common + value
        def score(rule):
            return sum(table[x, z, k, l, rule(x, z, k, l)] for x, z, k, l in indices)
        # A pointwise upper bound on all strategies, including quantum ones.
        upper = sum(max(table[x, z, k, l, a] for a in ('00','01','10','11'))
                    for x, z, k, l in indices)
        const = {a: score(lambda *_: a) for a in ('00', '11', '10')}
        forwarding = [score(lambda x, z, k, l: '00' if z ^ k == x else '10'),
                      score(lambda x, z, k, l: '11' if z ^ l == (1 ^ x) else '10')]
        budget = 2*max(sum(abs(v) for key, v in table.items() if key[0] == x) for x in bits)
        u = upper - const['10']
        d = [upper - const[a] for a in ('00', '11')]
        f = [upper - v for v in forwarding]
        if case == 0:
            assert u == 1 and d == [F(4, 100), F(6, 100)] and f == [0, 0]
        signed = [Counter(), Counter()]
        for x, z, k, l in indices:
            for i, key in enumerate((k, l)):
                signed[i][x, z, key] += table[x, z, k, l, str(i)*2] - table[x, z, k, l, '10']
        neg = [sum(max(0, -v) for v in a.values()) for a in signed]
        pos = [{key: max(0, v) for key, v in a.items()} for a in signed]
        mass = [sum(a.values()) for a in pos]
        err = [sum(v for (x, z, k), v in a.items() if z ^ k != x ^ i)
               for i, a in enumerate(pos)]
        for i in bits:
            assert mass[i] == u - d[i] + neg[i] <= u
            assert neg[i] <= d[i] and err[i] <= f[i]
        diff = sum(abs(sum(pos[0][x, z, k] - pos[1][x, z, k] for k in bits))
                   for x, z in product(bits, repeat=2))
        assert diff <= sum(d) + sum(neg)
        signed_diff = sum(abs(sum(signed[0][x, z, k] - signed[1][x, z, k] for k in bits))
                          for x, z in product(bits, repeat=2))
        assert signed_diff <= sum(d)
        G = (sum(mass) + diff)/2
        assert sum(mass) - G >= u - sum(d)
        lhs = max(0, u - sum(d) - sum(f))
        # Check the positive overlap directly before the scalar bound.
        overlap = sum(min(sum(a[x, z, k] for k in bits) for a in pos)
                      for x, z in product(bits, repeat=2))
        assert lhs <= overlap == sum(mass) - G
        assert lhs**2 <= budget*u
        useful += int(lhs > 0)
    assert useful == 35
    # Corner values from the separating-plane step.
    e = F(1, 96)
    assert F(1, 2) - 4*F(1, 32) - 6*e - F(1, 128) == F(39, 128) > F(1, 4)
    assert F(1, 2) + F(1, 32) + e < 1
    print(f'PASS {useful} signed tests with a positive left side and unequal releases')


def test_separation():
    # A toy convex hull (real score, gap 1, gap 2). Test both signs of the dual.
    points = [(F(1, 2), 0, 0), (F(0), 0, 0), (F(1), 1, 0), (F(1), 0, -1)]
    for denom in (32, 64, 128):
        r = F(1, denom)
        coeff = F(1, 2), F(-1, 2)
        upper = max(w - coeff[0]*x - coeff[1]*y for w, x, y in points)
        dual = upper + r*sum(map(abs, coeff))
        best = F(0)
        for i in range(5):
            for j in range(5-i):
                weights = (1-(i+j)*r/2, 0, i*r/2, j*r/2)
                w, x, y = [sum(a*b for a, b in zip(weights, col)) for col in zip(*points)]
                if max(abs(x), abs(y)) <= r:
                    best = max(best, w)
        assert best == dual == F(1, 2)+r
    print('PASS finite separating-plane example with both coefficient signs')


def test_adaptive():
    # A two-state adaptive tester. Questions depend on the preceding transcript.
    def accept(pattern, side):
        mass = [F(1), F(0)]
        for i, marked in enumerate(pattern):
            out = [F(0), F(0)]
            for state, weight in enumerate(mass):
                question = (state + side + i) % 2
                p = F(1 + question + marked*(3 - 2*question), 6)
                out[1] += weight*p
                out[0] += weight*(1-p)
            mass = out
        return mass[1]
    for q in range(1, 9):
        gaps = {pat: accept(pat, 1)-accept(pat, 0) for pat in product(range(2), repeat=q)}
        base = gaps[(0,)*q]
        h = sum(g for pat, g in gaps.items() if sum(pat) == 1)/q
        for t in (F(0), F(1, 13), F(1, 2), F(1)):
            total = multi = F(0)
            for pat, g in gaps.items():
                k = sum(pat)
                weight = t**k * (1-t)**(q-k)
                total += weight*g
                if k >= 2:
                    multi += weight*g
            assert total == (1-t)**q*base + q*t*(1-t)**(q-1)*h + multi
            assert abs(multi) <= comb(q, 2)*t**2
            assert abs(total) <= abs(base)+q*t*abs(h)+comb(q, 2)*t**2
            # The transition is affine in the mark. Mix at each step
            # directly and compare with the complete pattern expansion.
            assert total == accept((t,)*q, 1)-accept((t,)*q, 0)
    print('PASS exact adaptive mixtures for 1 through 8 calls')


def test_headers():
    # One bit position. All positions are independent.
    for Q in range(1, 4):
        for q in range(1, Q+1):
            old, new = Counter(), Counter()
            for mask in range(1 << Q):
                for rows in product(range(1 << Q), repeat=q):
                    pairs = []
                    tokens = []
                    for i, selected in enumerate(rows):
                        origin = selected ^ (mask & (1 << i))
                        pairs.append((origin, origin ^ (1 << i)))
                        tokens.append(bin(selected).count('1') % 2)
                    old[tuple(pairs), tuple(tokens), mask] += 1
            for rows in product(range(1 << Q), repeat=q):
                for keys in product(range(2), repeat=q):
                    for unused in range(1 << (Q-q)):
                        mask = unused << q
                        pairs = []
                        for i, row in enumerate(rows):
                            mask |= (keys[i] ^ (bin(row).count('1') % 2)) << i
                            pairs.append((row, row ^ (1 << i)))
                            selected = row ^ (mask & (1 << i))
                            assert bin(selected).count('1') % 2 == keys[i]
                        new[tuple(pairs), keys, mask] += 1
            assert old == new and sum(new.values()) == 1 << (Q*(q+1))
    # An arbitrary toy pad to check only the permutation identity.
    pad = (1, 6, 2, 7)
    for x, y, bit in product(range(8), range(8), range(2)):
        direct, pair = Counter(), Counter()
        for j, u, v in product(range(2), range(4), range(4)):
            slots = [0, 0]
            slots[j] = (x, y)[bit] ^ pad[u]
            slots[1-j] = (y, x)[bit] ^ pad[v]
            direct[tuple(slots), j, u] += 1
            slots[j], slots[1-j] = x ^ pad[u], y ^ pad[v]
            pair[tuple(slots), j ^ bit, (u, v)[bit]] += 1
        assert direct == pair
    print('PASS slot orientations and all one-bit header laws through Q=3')


def pop(x):
    return bin(x).count('1')


def pauli_phase(p):
    # Gaussian integers as pairs. Never round a matrix entry.
    return ((1, 0), (0, 1), (-1, 0), (0, -1))[p % 4]


def gadd(x, y):
    return x[0]+y[0], x[1]+y[1]


def conj(x):
    return x[0], -x[1]


def gmul(x, y):
    return x[0]*y[0]-x[1]*y[1], x[0]*y[1]+x[1]*y[0]


ZERO = (0, 0)
ONE = (1, 0)


def pauli_entry(label, r, c):
    # (-1)^b i^|x&z| X^x Z^z at row r, column c.
    x, z, b = label
    if r != c ^ x:
        return ZERO
    return pauli_phase(pop(x & z) + 2*(b+pop(z & c)))


def labels(d):
    return [(x, z, b) for x, z, b in product(range(d), range(d), range(2)) if x or z]


def test_pauli_covariance():
    for n, kappa in ((1, 1), (2, 1), (2, 2), (3, 2)):
        d = 2**n
        means, moments = Counter(), Counter()
        nk = 0
        for x, z, b in labels(d):
            other = [(0, 0, 0)] if kappa == 1 else labels(d)
            for u, w, a in other:
                if (x, z) == (u, w) or (pop(x & w)+pop(z & u)) % 2:
                    continue
                # F is the sum of the nonidentity stabilizer elements.
                terms = {(x, z): (-1)**b}
                if kappa == 2:
                    rot = (pop(x & z)+pop(u & w)+2*pop(z & u)
                           - pop((x ^ u) & (z ^ w))) % 4
                    assert rot in (0, 2)
                    terms[u, w] = (-1)**a
                    terms[x ^ u, z ^ w] = (-1)**(a + b + rot//2)
                nk += 1
                for i, v in terms.items():
                    means[i] += v
                    for j, t in terms.items():
                        moments[i, j] += v*t
        assert len(means) == d*d-1 and not any(means.values())
        beta = F(d*(2**kappa - 1), d*d-1)
        # Each unnormalized Pauli has squared HS norm d.
        for i, j in product(means, repeat=2):
            assert F(d*moments[i, j], nk) == (beta if i == j else 0)
        assert beta <= F(2**kappa, d)
    print('PASS signed Pauli frames for one and two logical bits through n=3')


def response(key, flag):
    # The unnormalized effect 2B = I + a signed one-qubit Pauli.
    if len(key) == 1:
        x, z, b = key[0]
        if x < 2 and (x or z & 1):
            lab = (x, z & 1, b ^ (flag & (z >> 1)))
        else:
            lab = (1, 0, flag)
    else:
        x, z, b = key[0]
        u, v, a = key[1]
        lab = (1, (x+z+u+v) % 2, a ^ b ^ flag)
    return [[gadd((int(r == c), 0), pauli_entry(lab, r, c)) for c in range(2)]
            for r in range(2)]


def check_gram(h, d, q, denom):
    gram = [[ZERO, ZERO], [ZERO, ZERO]]
    for r in range(2*d**q):
        for c in range(0, 2*d**q, 2):
            for i, j in product(range(2), repeat=2):
                gram[i][j] = gadd(gram[i][j], gmul(conj(h[r][c+i]), h[r][c+j]))
    assert gram[0][1] == conj(gram[1][0])
    assert gram[0][0][1] == gram[1][1][1] == 0
    upper = F(d, d*d-1)**q * denom**2
    left = upper - gram[0][0][0]
    right = upper - gram[1][1][0]
    assert left >= 0 and right >= 0 and left*right >= sum(x*x for x in gram[0][1])
    assert gram[0][0][0] + gram[1][1][0] > 0


def test_choi_and_gram():
    d = 4
    signed = labels(d)
    real_minus_dummy = reference = ZERO
    for q in (1, 2):
        for flag in (0, 1):
            size = 2*d**q
            h = [[ZERO for _ in range(size)] for _ in range(size)]
            for key in product(signed, repeat=q):
                b = response(key, flag)
                for u in range(d**q):
                    v, weight = 0, ONE
                    for t, lab in enumerate(key):
                        r = (u // (d**t)) % d
                        c = r ^ lab[0]
                        v += c * d**t
                        # F is transposed in the Choi formula.
                        weight = gmul(weight, pauli_entry(lab, c, r))
                    for i, j in product(range(2), repeat=2):
                        h[2*u+i][2*v+j] = gadd(h[2*u+i][2*v+j], gmul(weight, b[i][j]))
                if q == 1:
                    # The high input bit is measured; the other qubit is stored.
                    for i, j in product(range(2), repeat=2):
                        p = pauli_entry(key[0], 2*flag+i, 2*flag+j)
                        real_minus_dummy = gadd(real_minus_dummy, gmul(p, b[j][i]))
            assert all(h[r][c] == conj(h[c][r]) for r, c in product(range(size), repeat=2))
            check_gram(h, d, q, 2*len(signed)**q)
            if q == 1:
                for i, j in product(range(2), repeat=2):
                    reference = gadd(reference, h[2*(2*flag+i)+i][2*(2*flag+j)+j])
    assert real_minus_dummy == reference and reference[1] == 0
    difference = F(reference[0], 2*d*len(signed))
    assert difference == F(1, 5) and difference**2 <= 2*F(d, d*d-1)
    print('PASS exact complex Choi gap 1/5 and one- and two-block Gram bounds')


def test_parameters():
    for lam in range(2, 257):
        w = 10*lam.bit_length()
        N = 2*((lam+1)*w+2*lam)
        b = (2*lam*lam).bit_length()
        h = N*b+2*lam
        seed = N*lam*w+lam*w+h
        assert N*(lam+1)*w >= seed+1
        assert 4*N*lam*lam < (1 << w)
        assert N-(lam+1)*w >= 4*lam
        for Q in (1, 2, 5, lam):
            n = (Q+1)*(seed+2*lam)
            a = n-seed-2*lam
            # At full quota an even split exactly fills the cap. One fewer
            # transmitted qubit, with the same storage slack, would fail.
            assert ceil_div(Q*n, Q+1) == a
            assert ceil_div(Q*(n-1), Q+1) > a-1
            for q in (1, Q//2+1, Q):
                assert ceil_div(q*n, q+1) <= a
    for mu in range(2, 51):
        candidates = mu**3 - (mu-1)**3
        assert 1 <= candidates <= 3*mu**2
    for m in range(2, 10):
        for k in range(1, m):
            M, K = 2**m, 2**k
            toy = [(13*t+5) % M for t in range(K)]
            attainable = {s ^ t for s, t in permutations(toy, 2)}
            assert 0 not in attainable and len(attainable) <= K*(K-1)//2
            # Count reachable nonzero differences independently by translation.
            outputs = set(toy)
            assert attainable == {delta for delta in range(1, M)
                                  if any((y ^ delta) in outputs for y in toy)}
    print('PASS parameter arithmetic, storage bounds and seed-difference counts')


def verify_capacity_and_storage():
    test_openings()
    test_affine_lines()
    test_scores()
    test_separation()
    test_adaptive()
    test_headers()
    test_pauli_covariance()
    test_choi_and_gram()
    test_parameters()
    print('Comparison and storage bounds passed all nine checks.')


def main():
    verify_batch()
    verify_recovery()
    verify_compact()
    verify_capacity_and_storage()
    print("All finite checks passed. The security proofs are analytic.")


if __name__ == "__main__":
    main()
