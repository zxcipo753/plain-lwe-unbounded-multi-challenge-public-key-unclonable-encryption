#!/usr/bin/env python3
"""Deterministic finite checks for the v1.2.0 preprint. Standard library, Python 3.8+.

The script tests finite identities. It does not instantiate a secure key size,
the published NP proof system, an LWE assumption, or the asymptotic reductions.
The tests remain active with Python optimization enabled.
"""

from collections import Counter
from fractions import Fraction as F
from functools import reduce
from itertools import combinations, product
from math import comb
from operator import xor


def check(test, what):
    if not test:
        raise AssertionError(what)


def bits(x):
    return bin(x).count('1')


def dot(x, y):
    return bits(x & y) & 1


def parity_vector(rows, x):
    return sum(dot(row, x) << i for i, row in enumerate(rows))


def powers(k):
    return range(1 << k)


def ceilings(x):
    return (x - 1).bit_length()


def next_power(x):
    return 1 << ceilings(x)


def xor_all(it):
    return reduce(xor, it, 0)


def pad_blocks(m, h):
    tail = m + '1'
    tail += '0' * (-len(tail) % (h-1))
    return ('1' + '0' * (h-1),) + tuple(
        '0' + tail[i:i+h-1] for i in range(0, len(tail), h-1))


def check_parameters():
    # Two independent ways to count the fields. Π and ρ are example widths.
    for lam in [2, 3, 4, 5, 8, 17, 32, 64, 103, 256, 513]:
        w = 10 * ceilings(lam + 1)
        h = lam*w
        N = 2*((lam+1)*w+2*lam)
        c = N*w
        b = ceilings(2*lam**2+1)
        tau = h + N*b + 2*lam
        kappa = N*h + tau
        check(N*(h+w) >= kappa+1 and N >= 2*h, 'PRG stretch and matrix size')
        check(N-1-h > 2*lam, 'dual public matrix smoothing')
        check(4*N*(lam**2) < (1 << w), 'bounded noise margin')
        g, B = 1+kappa, next_power(lam)
        raw = 1+2*g
        r = 1
        layers, selector_pairs = 0, 0
        expanded = lam * ceilings(lam)
        public = 0
        for d in range(lam+1):
            t = (d+1)*lam
            copies = B if d else 1
            f = r*(t+1)
            layers += f*(4*g + 2*raw*c) + r*raw + 2*t*r*raw
            expanded += r*((t+1)*(4*g+2*raw*c) + raw + 2*t*raw)
            selector_pairs += f*copies
            public += 2*copies*r*(t+1)*N*h
            r = t
        L = r*(g+kappa*tau)
        n = L+lam
        K, W = L+3*n-2, n+2*lam
        check(K == L + (L+lam-1) + (2*n-1), 'Hankel widths')
        auth = 2*lam*(n+lam)+2*W
        d0 = next_power(4*h*h)**2
        pi, rho = 137*lam, 51*lam
        public += (2*K+4)*N*h + h*(2*h) + 2*d0*c + rho
        check(public == (2*(selector_pairs+K)+4)*N*h + 2*h*h+2*d0*c+rho,
              'public layout')
        retained = (selector_pairs+K)*(N-1) + (N-1)
        selectors = selector_pairs + K
        check(retained + selectors == selectors*N + (N-1), 'secret layout')
        overhead = (lam*ceilings(lam) + layers + 2*r*kappa*c + 2*K*c
                    + auth*c + (g+K+auth)*c + pi+4*h*h+W)
        expanded += 2*r*(kappa*c) + c*(3*K + g + 2*auth) + pi + 2*(h*2*h) + W
        check(overhead == expanded, 'ciphertext layout')
        for factor in [1, 10, 1000]:
            m = factor*overhead
            check(F(m, 2*m+overhead) == F(factor, 2*factor+1), 'rate')
    words = [''.join(x) for n in range(9) for x in product('01', repeat=n)]
    for h in [2, 3, 5, 8]:
        enc = set(pad_blocks(m, h) for m in words)
        check(len(enc) == len(words), 'unique block encoding')
        for y in enc:
            check(all(y[i:] not in enc for i in range(1, len(y))), 'suffix-free')
    return '11 parameter sets and 2,044 framed strings'


def check_openings():
    # Toy dual-Regev instances. Exhaust all short preimages, ephemeral
    # secrets and errors for the displayed one-dimensional public matrices.
    P = 32
    row = (3, 19, 27)
    count = 0
    for r in powers(len(row)):
        public = row + (sum(a for i, a in enumerate(row) if (r >> i) & 1) % P,)
        images = [set(), set()]
        for m, secret in product(range(2), range(P)):
            for noise in product((-1, 0, 1), repeat=len(public)):
                c = tuple((a*secret+e+(P//2)*m*(i == len(row))) % P
                          for i, (a, e) in enumerate(zip(public, noise)))
                images[m].add(c)
                residue = (c[-1]-sum(c[i] for i in range(len(row)) if (r >> i) & 1)) % P
                check(int(P//4 <= residue < 3*P//4) == m, 'all-openings correctness')
                count += 1
        check(not (images[0] & images[1]), 'binding')
        for k0, k1 in product(range(2), repeat=2):
            targets = [min(images[k0]), max(images[k1])]
            for slot, claimed in product(range(2), repeat=2):
                check((targets[slot] in images[claimed]) == (claimed == (k0, k1)[slot]),
                      'slot-specific binding')
    return '{:,} dual-Regev openings and both committed slots'.format(count)


def gf8_mul(a, b):
    value = 0
    for _ in range(3):
        value ^= a if b & 1 else 0
        a <<= 1
        if a & 8:
            a ^= 0b1011
        b >>= 1
    return value


def small_code(key):
    value = 0
    for x in powers(3):
        y = 0
        for j in reversed(range(3)):
            y = gf8_mul(y, x) ^ ((key >> j) & 1)
        for z in powers(3):
            value |= dot(y, z) << (8*x + z)
    return value


def check_switches():
    code = [small_code(t) for t in powers(3)]
    d = 64
    dist = min(bits(a ^ b) for a, b in combinations(code, 2))
    check(4*dist >= d, 'minimum distance')
    tests = 0
    for target in code:
        others = [x for x in code if x != target]
        for n in [1, 2, 3, 5, 7]:
            r = 4*ceilings(2*n)
            for listed in combinations(others, n):
                # Exact count of with-replacement patterns by inclusion-exclusion.
                avoid = 0
                for j in range(n+1):
                    for subset in combinations(listed, j):
                        disagree = 0
                        for x in subset:
                            disagree |= target ^ x
                        avoid += (-1)**j * (d-bits(disagree))**r
                check(2*avoid >= d**r, 'conditional coverage')
                check(F(avoid, (2*d)**r) >= F(1, 2**(r+1)), 'joint pattern')
                tests += 1
    # Direct truth table including repeated positions with incompatible bits.
    for pattern in product(range(6), repeat=3):
        live = {(z//2, (z & 1)^1) for z in pattern}
        for v in powers(3):
            matches = all(((v >> (z//2)) & 1) == (z & 1) for z in pattern)
            witness = any((j, (v >> j) & 1) in live for j in range(3))
            check(witness != matches, 'switch complement')
    return '{} exact pattern probabilities, distance {}/64'.format(tests, dist)


def gate(alpha, gamma, u, v, d, delta, U, V):
    a, b = u ^ alpha, v ^ gamma
    table = tuple(d ^ ((i ^ alpha) & (j ^ gamma) & delta)
                  ^ ((U >> (2*i+j)) & 1) ^ ((V >> (2*i+j)) & 1)
                  for i, j in product(range(2), repeat=2))
    X = (a, (U >> (2*a)) & 1, (U >> (2*a+1)) & 1)
    Y = (b, (V >> b) & 1, (V >> (2+b)) & 1)
    return table, X, Y


def open_gate(view):
    table, X, Y = view
    a, b = X[0], Y[0]
    return table[2*a+b] ^ X[1+b] ^ Y[1+a]


def check_tables():
    laws = {}
    for d, delta, u, v in product(range(2), repeat=4):
        out = d ^ (u & v & delta)
        law = Counter()
        for a, b, U, V in product(range(2), range(2), powers(4), powers(4)):
            view = gate(a, b, u, v, d, delta, U, V)
            check(open_gate(view) == out, 'cell correctness')
            law[view] += 1
        check(law == laws.setdefault(out, law), 'active table law')
    check(len(laws) == 2, 'two conditional laws')
    for h0, h1, y, row, coins in product(range(2), range(2), powers(2), powers(3), powers(2)):
        y |= 4
        delta = h1 ^ h0
        shares = [coins & 1, coins >> 1, h0 ^ (bits(coins) & 1)]
        got = 0
        for j in range(3):
            view = gate(j & 1, 1 ^ (j & 1), (y >> j) & 1, (row >> j) & 1,
                        shares[j], delta, (5*j+6) % 16, (7*j+3) % 16)
            got ^= open_gate(view)
        expected = h1 if dot(y, row) else h0
        check(got == expected, 'affine row equality')
        if h0 == h1:
            check(got == h0, 'independent handle on arbitrary valid choices')
    return '16,384 complete cell views and 512 affine rows'


def check_two_layers():
    # Four-bit labels. These deterministic pad values check the evaluation
    # identity only. They are not a pseudorandomness experiment.
    def tables(width, pairs, salt):
        rows = []
        for j, (h0, h1) in enumerate(pairs):
            shares = [(salt+7*i+3*j) % 16 for i in range(width)]
            shares.append(h0 ^ xor_all(shares))
            cells = []
            for i, share in enumerate(shares):
                a = (i+j+salt) & 1
                b = (i+2*j+salt//2) & 1
                U = [(salt+5*k+2*i+3*j) % 16 for k in range(4)]
                V = [(3*salt+7*k+5*i+j) % 16 for k in range(4)]
                T = [share ^ ((h0 ^ h1) if ((k//2)^a) & ((k%2)^b) else 0)
                     ^ U[k] ^ V[k] for k in range(4)]
                Xs = [(u^a, U[2*(u^a)], U[2*(u^a)+1]) for u in range(2)]
                Ys = [(v^b, V[v^b], V[(v^b)+2]) for v in range(2)]
                cells.append((T, Xs, Ys))
            rows.append(cells)
        labels = [[8*(u ^ ((i+salt) & 1)) + ((5*u+3*i+salt) & 7)
                   for u in range(2)] for i in range(width)]
        return rows, labels

    def evaluate(data, selected, M):
        rows, labels = data
        chosen = [pair.index(z) for pair, z in zip(labels, selected)] + [1]
        return [xor_all(open_gate((T, Xs[chosen[i]], Ys[(m >> i) & 1]))
                        for i, (T, Xs, Ys) in enumerate(row)) for m, row in zip(M, rows)]

    tests = 0
    for programmed in [False, True]:
        handles = (3, 13 if programmed else 3)
        top = tables(2, [handles], 9)
        pairs = top[1] if programmed else [(z[0], z[0]) for z in top[1]]
        last = tables(3, pairs, 4)
        for y in powers(3):
            selected = [labels[(y >> i) & 1] for i, labels in enumerate(last[1])]
            for M in product(powers(4), repeat=2):
                middle = evaluate(last, selected, M)
                x = parity_vector(M, y | 8)
                for r in powers(3):
                    actual = evaluate(top, middle, [r])[0]
                    check(actual == handles[dot(r, x | 4)], 'two-layer computation')
                    if not programmed:
                        check(actual == 3, 'the auxiliary handle agrees for every selector')
                    tests += 1
    return '{:,} complete two-layer choices in honest and programmed cores'.format(tests)


def shear_labels(n, s, J, L, x, z):
    dn = (1 << n)-1
    sn = (1 << s)-1
    xd, xz, xx = (x & dn), (x >> n) & sn, x >> (n+s)
    zd, zz, zx = (z & dn), (z >> n) & sn, z >> (n+s)
    change = parity_vector(J, xx)
    xd ^= change & dn
    xz ^= change >> n
    xz ^= parity_vector(L, xd | (xx << n))
    zx ^= xor_all(r for i, r in enumerate(J) if (z >> i) & 1)
    change = xor_all(r for i, r in enumerate(L) if (zz >> i) & 1)
    zd ^= change & dn
    zx ^= change >> n
    return (xd | (xz << n) | (xx << (n+s)),
            zd | (zz << n) | (zx << (n+s)))


def check_authentication():
    total = 0
    for n, s in [(1, 1), (2, 1), (1, 2)]:
        W = n + 2*s
        labels = list(powers(W))
        accepted = Counter()
        keys = 0
        for J in product(powers(s), repeat=n+s):
            for L in product(powers(n+s), repeat=s):
                both = [shear_labels(n, s, J, L, v, v) for v in labels]
                # Images of x and z are independent linear maps.
                for i, j in product(range(W), repeat=2):
                    check(dot(both[1 << i][0], both[1 << j][1]) == int(i == j),
                          'inverse transpose on the basis')
                xv = [x for x in labels if ((both[x][0] >> n) & (2**s-1)) == 0]
                zv = [z for z in labels if (both[z][1] >> (n+s)) == 0]
                accepted.update(product(xv, zv))
                keys += 1
        check(accepted[0, 0] == keys, 'identity maps to the replay ray')
        for x, z in product(labels, repeat=2):
            if x or z:
                check(accepted[x, z] * 2**s <= keys, 'nonidentity trap acceptance')
                total += 1
    W = 3
    for dx, dz in product(powers(W), repeat=2):
        twirl = sum((-1)**(dot(dx, b) ^ dot(dz, a))
                    for a, b in product(powers(W), repeat=2))
        check(twirl == (4**W if dx == dz == 0 else 0), 'Pauli character')
    return '{} nonidentity Pauli labels, 3 layouts, exact twirl'.format(total)


def matrix(rows):
    return tuple(tuple(F(x) for x in row) for row in rows)


def eye(n):
    return matrix([[int(i == j) for j in range(n)] for i in range(n)])


def times(A, k):
    return tuple(tuple(v*k for v in row) for row in A)


def add(*args):
    return tuple(tuple(sum(entries) for entries in zip(*rows)) for rows in zip(*args))


def sub(A, B):
    return add(A, times(B, -1))


def transpose(A):
    return tuple(zip(*A))


def mul(*args):
    def pair(A, B):
        check(len(A[0]) == len(B), 'shape')
        return tuple(tuple(sum(a*b for a, b in zip(row, col))
                           for col in transpose(B)) for row in A)
    return reduce(pair, args)


def kron(A, B):
    return tuple(tuple(a*b for a in rowA for b in rowB) for rowA in A for rowB in B)


def mpow(A, n):
    result = eye(len(A))
    while n:
        if n & 1:
            result = mul(result, A)
        A = mul(A, A)
        n >>= 1
    return result


def inverse(A):
    n = len(A)
    work = [list(a+b) for a, b in zip(A, eye(n))]
    for i in range(n):
        p = next(j for j in range(i, n) if work[j][i])
        work[i], work[p] = work[p], work[i]
        val = work[i][i]
        work[i] = [x/val for x in work[i]]
        for j in range(n):
            if i != j:
                work[j] = [x-work[j][i]*y for x, y in zip(work[j], work[i])]
    return matrix([row[n:] for row in work])


def psd(A):
    if A != transpose(A):
        return False
    while A:
        if A[0][0] < 0:
            return False
        if not A[0][0]:
            if any(A[0]):
                return False
            A = tuple(row[1:] for row in A[1:])
        else:
            A = tuple(tuple(x-row[0]*y/A[0][0] for x, y in zip(row[1:], A[0][1:]))
                      for row in A[1:])
    return True


def average(items):
    data = list(items)
    return times(add(*data), F(1, len(data)))


I = eye(2)
Z = matrix([[1, 0], [0, -1]])
X = matrix([[0, 1], [1, 0]])
PZ = times(add(I, Z), F(1, 2))
PX = times(add(I, X), F(1, 2))


def check_replay():
    # Four possible query basis states with a nontrivial reference.
    # Ray 0 is excluded. The trap space contains basis vectors 0,1,2.
    # Only 1 passes all the remaining tests.
    vecs = [(1, 2), (3, -1), (-2, 1), (1, -3)]
    norm = sum(x*x for v in vecs for x in v)
    pieces = [times(matrix([[x*y for y in v] for x in v]), F(1, norm)) for v in vecs]
    marg = add(*pieces)
    scored = add(*pieces[1:3])
    fail = add(pieces[0], pieces[2], pieces[3])
    success = pieces[1]
    check(marg == add(fail, success) and psd(sub(scored, success)), 'failure instrument')
    check(psd(sub(marg, fail)) and psd(success), 'classical answer trace distance')
    check(sum(marg[i][i] for i in range(2)) == 1, 'reference normalization')
    return 'entangled reference with a strict trap-versus-acceptance inequality'


def quadratic(D, x):
    return sum(((x >> i) & 1)*bits(row & x) for i, row in enumerate(D)) % 4


def hankel(key, rows, cols):
    return tuple((key >> i) & ((1 << cols)-1) for i in range(rows))


def check_coherent():
    # Two classical branches, four-dimensional quantum body and one answer bit.
    # Failure is encoded by 0, a successful answer by 1. The challenge
    # eigenvector is a superposition of two computational basis states.
    ray = kron(PX, PZ)
    other = kron(PX, sub(I, PZ))
    traps = add(ray, other, kron(sub(I, PX), PZ))
    valid = add(ray, other)
    check(mul(valid, ray) == ray and psd(sub(traps, valid)), 'replay is an eigenray')
    def response(accept):
        return add(kron(sub(eye(4), accept), I), kron(accept, X))
    one = PZ
    two = sub(I, PZ)
    unchanged = kron(two, response(kron(PZ, PX)))
    game = add(kron(one, response(sub(valid, ray))), unchanged)
    filtered = add(kron(one, eye(8)), unchanged)
    B = kron(one, kron(sub(traps, ray), I))
    delta = sub(game, filtered)
    for U in (game, filtered):
        check(mul(transpose(U), U) == eye(16), 'answer oracle is unitary')
    check(mul(B, B) == B and mul(delta, B) == delta, 'difference supported on bad space')
    check(psd(sub(times(B, 4), mul(transpose(delta), delta))), 'unitary hybrid cost')
    check(mul(delta, kron(one, kron(ray, I))) == times(eye(16), 0), 'only exact replay')
    check(mul(delta, kron(one, kron(other, I))) != times(eye(16), 0),
          'game actually decrypts an orthogonal input')
    # A second comparison, when physical keys coincide but the classical
    # handle maps differ on one allowed outcome.
    actual = response(valid)
    auxiliary = response(ray)
    wrong = kron(other, I)
    check(mul(sub(actual, auxiliary), wrong) == sub(actual, auxiliary),
          'measured discrepancy contains the operator difference')
    return 'two 16-dimensional coherent oracles and both discrepancy projections'


def check_phase_block():
    # Exact fourth roots represented by exponents. Clear all denominators.
    rows_checked = 0
    for L, s in [(1, 1), (1, 2), (2, 1), (2, 2)]:
        n = L+s
        low = (1 << L)-1
        Dlist = [hankel(d, n, n) for d in powers(2*n-1)]
        Alist = [hankel(a, s, L) for a in powers(n-1)]
        for u in range(1, 2**L):
            count = Counter(parity_vector(A, u) for A in Alist)
            check(count == Counter({i: 2**(L-1) for i in powers(s)}), 'rectangular Hankel')
        for J in range(1, 2**n):
            count = Counter(parity_vector(D, J) for D in Dlist)
            check(count == Counter({i: 2**(n-1) for i in powers(n)}), 'square Hankel')
            for D in Dlist:
                DJ = parity_vector(D, J)
                for y in powers(n):
                    check((quadratic(D, y ^ J)-quadratic(D, y)-quadratic(D, J)
                           -2*dot(y, DJ)) % 4 == 0, 'binary carries in phase')
        # Compute all entries of the centered covariance by summing keys,
        # using the fact that for fixed (A,w) only graph differences occur.
        d = 1 << n
        roots = [(1, 0), (0, 1), (-1, 0), (0, -1)]
        phases = [[quadratic(D, y) for y in powers(n)] for D in Dlist]
        # For J and J' with distinct u, the mask inner product is exactly zero.
        for u, up in product(powers(L), repeat=2):
            sm = sum((-1)**dot(u ^ up, mask) for mask in powers(L))
            check(sm == (2**L if u == up else 0), 'mask orthogonality')
        for u in range(1, 2**L):
            for v in powers(s):
                J = u | (v << L)
                valid = sum(parity_vector(A, u) == v for A in Alist)
                for y, yp in product(powers(n), repeat=2):
                    nums = Counter((f[y ^ J]-f[y]-f[yp ^ J]+f[yp]) % 4 for f in phases)
                    re, im = (sum(nums[a]*roots[a][b] for a in range(4)) for b in (0, 1))
                    check(im == 0 and
                          re*valid*(1 << s) == int(y == yp)*len(Dlist)*len(Alist),
                          'covariance within one difference')
                    rows_checked += 1
        # Character average from the hidden t in the prepared state.
        for A in Alist:
            for J in range(d):
                u, v = J & low, J >> L
                value = 0
                for t in powers(s):
                    shift = xor_all(row for i, row in enumerate(A) if (t >> i) & 1)
                    value += (-1)**(dot(u, shift) ^ dot(t, v))
                check(value == int(parity_vector(A, u) == v)*(1 << s),
                      'subspace projector entry')
    return '{} same-difference covariance sums and all cross masks'.format(rows_checked)


def check_harmonic():
    # Real reflections with noncommuting values. Solve the infinite geometric
    # average by an exact 4-by-4 linear system on a local matrix.
    B = times(matrix([[3, 4], [4, -3]]), F(1, 5))
    C = times(matrix([[5, -12], [-12, -5]]), F(1, 13))
    refs = [[Z, X, B, I], [C, times(Z, -1), I, X]]
    eta = F(1, 8)
    cg = (1 + 1/(1-eta))/4
    for family in refs:
        check(all(mul(A, A) == I for A in family), 'reflection')
    total = [times(I, 0), times(I, 0)]
    noncommuting = False
    for x in range(2):
        signs = [(-1)**dot(r, x | 2) for r in range(4)]
        L, H, measurements = [], [], []
        for i, family in enumerate(refs):
            hi = average(times(A, chi) for A, chi in zip(family, signs))
            measurements.append([times(add(I, times(A, chi)), F(1, 2))
                                 for A, chi in zip(family, signs)])
            T = average(kron(A, A) for A in family)
            lhs = sub(eye(4), times(T, 1-eta))
            h2 = mul(hi, hi)
            col = tuple((el,) for row in h2 for el in row)
            sol = mul(inverse(lhs), times(col, eta))
            D = matrix([[sol[0][0], sol[1][0]], [sol[2][0], sol[3][0]]])
            TD = average(mul(A, D, A) for A in family)
            check(add(times(h2, eta), times(TD, 1-eta)) == D, 'geometric series')
            total[i] = add(total[i], D)
            Li = add(D, times(I, eta**2))
            check(psd(sub(Li, times(h2, eta))), 'harmonic lower bound')
            lhs = average(mul(P, Li, P) for P in measurements[-1])
            rhs = add(times(Li, cg), times(add(mul(hi, Li), mul(Li, hi)), F(1, 4)))
            check(psd(sub(rhs, lhs)), 'same-mask mixed term')
            noncommuting |= mul(hi, Li) != mul(Li, hi)
            L.append(kron(Li, I) if not i else kron(I, Li))
            H.append(kron(hi, I) if not i else kron(I, hi))
        harmonic = inverse(add(*(inverse(M) for M in L)))
        weights = [mul(inverse(M), harmonic) for M in L]
        check(add(*weights) == eye(4), 'partition of unity')
        for M, V, hi in zip(L, weights, H):
            check(mul(M, V) == harmonic and psd(V), 'harmonic partition')
            check(psd(sub(harmonic, times(mul(V, hi, hi, V), eta))), 'quadratic bound')
        W = average(kron(a, b) for a, b in zip(*measurements))
        # Ordered-pair bound before the final Cauchy-Schwarz simplification.
        for i, j in [(0, 1), (1, 0)]:
            Vi, Vj = weights[i], weights[j]
            A = mul(Vi, W, Vj)
            B1 = mul(Vi, H[i], Vj)
            B2 = mul(Vj, H[j], Vi)
            bound = add(times(mul(Vi, Vj), cg),
                        times(add(B1, transpose(B1), B2, transpose(B2)), F(1, 8)))
            check(psd(sub(bound, times(add(A, transpose(A)), F(1, 2)))),
                  'harmonic cross term')
    check(noncommuting, 'noncommuting example required')
    check(all(psd(sub(I, t)) for t in total), 'sum of normalized walks')
    return 'exact infinite local walks and shared-mask cross terms'


def check_affine_laws():
    # The selected branch is shared across all receivers. Only one header
    # uses complementary messages in this change of variables.
    for width in (1, 2, 3):
        mask = (1 << width)-1
        old = Counter()
        new = Counter()
        for e, k in product(powers(width), repeat=2):
            branch0 = k ^ e
            branch1 = k ^ (mask ^ e)
            old[e, k, branch0, branch1] += 1
        for a, k in product(powers(width), repeat=2):
            e = a ^ k
            new[e, k, a, a ^ mask] += 1
            selected = (a & (mask ^ e)) | ((a ^ mask) & e)
            check(selected == k, 'header selection')
        check(new == old, 'singleton header joint law')
    # Two children. One parent bit and two child bits per child.
    active = Counter()
    ideal = Counter()
    chosen = range(1, 4)
    for x, a, b, ca, cb in product(range(2), chosen, chosen, range(2), range(2)):
        for u, v in product(powers(2), repeat=2):
            if (dot(a, u) ^ ca) == x == (dot(b, v) ^ cb):
                active[x, a, b, ca, cb, u, v] += 1
    for u, v, x, a, b in product(powers(2), powers(2), range(2), chosen, chosen):
        ideal[x, a, b, x ^ dot(a, u), x ^ dot(b, v), u, v] += 1
    check(active == ideal and len(active) == 288, 'good-rank joint law')
    for y, yp in product(powers(2), repeat=2):
        val = sum((-1)**(dot(a, y) ^ dot(a, yp)) for a in powers(2))
        check(val == 4*int(y == yp), 'affine density orthogonality')
    palette = [PZ, PX, sub(I, PX), times(PZ, F(1, 3)), I]
    def effect(x, a, c):
        return palette[(2*x + 3*a + c + x*a*c) % len(palette)]
    base = average(effect(x, a, c) for x, a, c in product(range(2), powers(2), range(2)))
    varying = [average(effect(x, a, dot(a, y) ^ x)
                       for a, x in product(powers(2), range(2))) for y in powers(2)]
    bessel = average(mpow(sub(t, base), 2) for t in varying)
    check(psd(sub(times(I, F(1, 4)), bessel)), 'Bessel with exact (2^m-1)/2^n')
    check(any(mul(t, base) != mul(base, t) for t in varying), 'noncommuting means')
    return 'singleton headers, 288 joint preimages and a matrix Bessel example'


def check_jordan():
    # Alternating projectors, counting successive agreements.
    cases = 0
    for a, b, c in [(0, 1, 1), (1, 0, 1), (3, 4, 5), (5, 12, 13)]:
        Q = times(matrix([[a*a, a*b], [a*b, b*b]]), F(1, c*c))
        u = F(a*a, c*c)
        for L in range(1, 7):
            masses = Counter()
            for outcomes in product(range(2), repeat=L):
                psi = matrix([[1], [0]])
                prev, hits = 1, 0
                for j, out in enumerate(outcomes):
                    M = PZ if j % 2 else Q
                    psi = mul(M if out else sub(I, M), psi)
                    hits += int(prev == out)
                    prev = out
                masses[hits] += mul(transpose(psi), psi)[0][0]
            for k in range(L+1):
                check(masses[k] == comb(L, k)*(u**k)*(1-u)**(L-k), 'binomial law')
                cases += 1
    return '{} alternating-projector probabilities, including endpoints'.format(cases)


def count_effect(effects, k):
    p = len(effects)
    terms = [times(eye(2**p), 0)]
    for flags in product(range(2), repeat=p):
        if sum(flags) >= k:
            terms.append(reduce(kron, (E if f else sub(I, E) for E, f in zip(effects, flags))))
    return add(*terms)


def check_counts():
    # Noncommuting low filters at two sites. The first is an actual
    # binomial polynomial of degree 3 applied to a nonscalar effect.
    def low(F0):
        R = sub(I, F0)
        return add(mpow(R, 3), times(mul(F0, R, R), 3))
    old, new, gained = [], [], []
    for P, Q in [(PZ, PX), (sub(I, PX), PZ)]:
        R = low(add(times(I, F(1, 4)), times(P, F(1, 2))))
        Rnext = low(add(times(I, F(1, 5)), times(Q, F(3, 5))))
        prev = sub(I, mul(R, R))
        after = sub(I, mul(Rnext, Rnext))
        D = mul(R, after, R)
        gain = mul(R, sub(I, mpow(sub(I, D), 8)), R)
        slack = F(1, 3)  # N=4 makes 1/(2N+1) = 1/9
        check(mul(prev, after) != mul(after, prev), 'noncommuting filters')
        check(psd(gain) and psd(sub(I, add(prev, gain))), 'three-outcome POVM')
        check(psd(sub(add(prev, gain, times(I, slack)), after)), 'Gram substitution')
        old.append(prev)
        new.append(after)
        gained.append(gain)
    combined = [add(a, b) for a, b in zip(old, gained)]
    for prior, extra in product(range(3), repeat=2):
        k = 1+prior+extra
        rhs = add(count_effect(old, prior+1), count_effect(gained, extra+1))
        check(psd(sub(rhs, count_effect(combined, k))), 'count union')
        check(psd(sub(add(rhs, times(eye(4), 2*slack)), count_effect(new, k))),
              'count with Gram slack')
        for i in range(2):
            changed = list(old)
            changed[i] = new[i]
            other = [old[1-i]]
            piv = sub(count_effect(other, k-1), count_effect(other, k))
            factors = [piv, piv]
            factors[i] = sub(new[i], old[i])
            check(sub(count_effect(changed, k), count_effect(old, k)) == kron(*factors),
                  'pivotal identity')
    return 'noncommuting filters, 9 thresholds, 18 pivotal identities'


def check_quantifiers():
    cases = 0
    for c0, h0 in product(range(1, 11), range(1, 21)):
        D = 2*c0+h0+4
        C = 4*(D+c0+h0+5)
        k = 4*c0+2*h0+4
        check(2*c0-D < -h0, 'tag exponent')
        check(2*(D+c0)+1-C < -2*h0, 'summed square-root loss')
        check(4*c0-k < -2*h0, 'root exponent')
        cases += 1
    # Ordered images of unrestricted message pairs versus the format count.
    for m in range(1, 5):
        triples = set()
        for x, y, slot, s0, s1 in product(powers(m), powers(m), range(2), range(2), range(2)):
            slots = [0, 0]
            slots[slot] = x ^ (s0*(2**m-1))
            slots[1-slot] = y ^ (s1*(2**m-1))
            handles = ((slot, s0), (1-slot, s1))
            result = tuple(slots[j] ^ (key*(2**m-1)) for j, key in handles)
            check(result == (x, y), 'two openings')
            triples.add((tuple(slots), handles))
        check(2**(2*m) <= len(triples) <= 2**(2*m+4), 'format count')
    # With two one-bit handles, keep the low c+2 bits of the pair.
    # A decoder uniform on each fiber attains the average count bound.
    for m in range(1, 5):
        for c in range(2*m-1):
            code = {u: u % (1 << (c+2)) for u in powers(2*m)}
            sizes = Counter(code.values())
            success = sum(F(1, sizes[a]) for a in code.values()) / len(code)
            check(success == F(1 << (c+2), 1 << (2*m)), 'joint opening bound')
    return '{} proof-exponent budgets, exact slots and randomized openings'.format(cases)


def main():
    checks = [
        check_parameters, check_openings, check_switches, check_tables, check_two_layers,
        check_authentication, check_replay, check_coherent, check_phase_block, check_harmonic,
        check_affine_laws, check_jordan, check_counts, check_quantifiers,
    ]
    for i, fn in enumerate(checks, start=1):
        print('PASS {:02d}  {}'.format(i, fn()))
    print('All {} finite suites passed. No asymptotic security claim is machine-checked.'.format(
        len(checks)))


if __name__ == '__main__':
    main()
