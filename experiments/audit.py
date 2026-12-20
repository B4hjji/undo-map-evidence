"""Independent exact checks. This module has no project or third-party imports."""
from fractions import Fraction as F
from itertools import product
from math import exp, log, sqrt
import csv


def law(seq, sign):
    likelihood = F(1)
    for y in seq:
        likelihood *= F(4 + sign*y, 8)
    return likelihood


def verify():
    # Work with features multiplied by sqrt(2), then restore each inner product.
    for sign in (-1, 1):
        for z, a in product((-1, 1), repeat=2):
            target = (1, a*sign*z)
            source = (target[0], sign*target[1])
            q = F(source[1]-source[0], 2)
            assert q == F(a*z-1, 2) and q <= 0
            assert (a == z) == (q == 0)
        for positives in (64, 96):
            probe = [1]*positives + [-1]*(128-positives)
            m = [(1, F(a*sign, 4)) for a in probe]
            gram = [[sum(x[i]*x[j] for x in m)/F(256) for j in range(2)] for i in range(2)]
            assert gram[0][0] == F(1, 2) and gram[1][1] == F(1, 32)
            assert gram[0][1] == sign*F(2*positives-128, 1024)
            assert gram[0][0]*gram[1][1] > gram[0][1]**2
    seqs = list(product((-1, 1), repeat=8))
    probs = [(law(y, 1), law(y, -1)) for y in seqs]
    assert tuple(map(sum, zip(*probs))) == (1, 1)
    risk = sum(min(p, q) for p, q in probs)/2
    assert risk == F(127413, 524288)
    # Vertices of the two-dimensional cube of action probabilities.
    # At every step the minimum of the sum across worlds is attained at a vertex.
    def loss(actions, s):
        return sum(law((y,), s)*(a != s*y) for a, y in zip(actions, (-1, 1)))
    policies = list(product((-1, 1), repeat=2))
    assert min(loss(a, 1)+loss(a, -1) for a in policies) == F(3, 4)
    # Bayes cost under actual reset frequencies, allowing the evaluation reading.
    cost = sum(min(p*loss(a, 1)+q*loss(a, -1) for a in policies) for p, q in probs)/2
    assert cost == sum(min(law(y, 1), law(y, -1))
                       for y in product((-1, 1), repeat=9))/2
    return risk, cost



def check_replication():
    # Reconstruct one-sided KL bounds in probability space by bisection
    # on the likelihood ratio. Use the dual LP envelope for the budget floor.
    def endpoint(k, n, positive):
        p = k/n
        inside, outside = p, float(positive)
        for _ in range(60):
            q = (inside+outside)/2
            if q == outside or q == inside:
                break
            lr = (k*log(q/p) if k else 0) + ((n-k)*log((1-q)/(1-p)) if k < n else 0)
            if exp(lr) >= .001:
                inside = q
            else:
                outside = q
        return outside

    with open('results/replication.csv') as f:
        records = list(csv.DictReader(f))
    assert len(records) == 5
    n = 16384
    for row in records:
        c = int(row['episodes_total'])/n + 7*sqrt(log(1000)/(2*n))
        losses = {j: endpoint(int(row[f'fail_{j}']), n, False) for j in range(1, 9)}
        # max_{t>=0} min_b [L_b + t(b-C)] occurs at 0 or a crossing.
        slopes = {0.}
        for i, j in product(losses, repeat=2):
            if i < j:
                slopes.add(max(0., (losses[i]-losses[j])/(j-i)))
        floor = max(min(v+t*(j-c) for j, v in losses.items()) for t in slopes)
        upper = endpoint(int(row['adaptive_fail']), n, True)
        assert abs(floor - float(row['mixture_lower'])) < 1e-11
        assert abs(upper - float(row['risk_upper'])) < 1e-11
        assert upper < .05 < floor
    return len(records)


if __name__ == '__main__':
    p, cost = verify()
    print('Exact sign risk', p, float(p), 'optimal mean loss per step', cost, float(cost))
    print('Verified bound rows', check_replication())
