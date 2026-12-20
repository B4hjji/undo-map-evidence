"""Counterchecks raised during private review. No project data enter the algebra."""
from fractions import Fraction as F
from itertools import product
from math import comb
import unittest

import numpy as np

import acrobot
import inverse


class RefereeTests(unittest.TestCase):
    def test_persistent_fits(self):
        a = np.array([1, -1, -1, 1])
        source = np.column_stack([np.ones(4), a/4])/np.sqrt(2)
        for s in [-1, 1]:
            strict = F(0)
            for signs in product([-1, 1], repeat=8):
                y = np.array(signs)
                target = np.stack([np.ones((8, 4)), y[:, None]*a], axis=2)/np.sqrt(2)
                pooled = np.linalg.lstsq(target.reshape(-1, 2), np.tile(source, (8, 1)),
                                         rcond=None)[0].T
                np.testing.assert_allclose(pooled, np.diag([1, y.mean()/4]), atol=1e-12)
                self.assertGreaterEqual(abs(s-pooled[1, 1]), .75-1e-12)
                if y.mean():
                    fit = np.linalg.solve(target.mean(0).T@target.mean(0),
                                          target.mean(0).T@source).T
                    np.testing.assert_allclose(fit, np.diag([1, .25/y.mean()]), atol=1e-12)
                if s*y.mean() < 0:
                    k = int((s*y > 0).sum())
                    strict += F(5, 8)**k * F(3, 8)**(8-k)
            self.assertEqual(strict, F(2305341, 16777216))

    def test_independent_rows(self):
        # Enumerate the distribution of target averages from k independent frames.
        for k in (1, 8, 10, 11):
            xx, xy, yy = F(0), F(0), F(0)
            rx, ry = F(0), F(0)
            for a in (-1, 1):
                p = F(1, 4) if a == 1 else F(3, 4)
                y = F(-1, 4) if a == 1 else F(-1, 2)
                for j in range(k+1):
                    mass = comb(k, j)*p**j*(1-p)**(k-j)/2
                    x = F(j, 2*k)
                    xx += mass*x*x
                    xy += mass*x*y
                    yy += mass*y*y
                    rx += mass*(-p/2)*x
                    ry += mass*(-p/2)*y
            det = xx*yy-xy**2
            self.assertGreater(det, 0)
            u, v = (rx*yy-ry*xy)/det, (ry*xx-rx*xy)/det
            self.assertEqual((u, v), (F(-k, k+30), F(21, k+30)))
            self.assertEqual(u/2+v/4, F(21-2*k, 4*(k+30)))
            self.assertEqual(u/2+v/4 > 0, k <= 10)
            self.assertGreater(-u/2+v/4, 0)

    def test_cost_ranking_reverses(self):
        def law(y, s):
            p = (4+s*y[0])*F(1, 8)
            for a, b in zip(y, y[1:]):
                p *= (a == b)*F(3, 4)+(4+s*b)*F(1, 32)
            return p

        def risk(h, n):
            total = F(0)
            for path in product((-1, 1), repeat=h*n):
                likelihood = []
                for s in (-1, 1):
                    weight = F(1)
                    for i in range(0, len(path), h):
                        weight *= law(path[i:i+h], s)
                    likelihood.append(weight)
                total += min(likelihood)/2
            return total

        u = np.sqrt(15)/4
        v = np.sqrt((7/8)**2-(1/32)**2)+u/8
        self.assertLess((u*v)**2, u*v**9)
        self.assertEqual(risk(2, 2), F(369, 1024))
        self.assertEqual(risk(10, 1), F(1507474425789, 4398046511104))

    def test_covariance_endpoints(self):
        h = 16
        a = np.tile([-1, 1], h//2)
        basis = np.column_stack([np.ones(h), a])/np.sqrt(h)
        for r, expected in [(0, h/2), (1, 1)]:
            g = (1-.25**2)*np.outer(a, a)*(1-r)**abs(np.subtract.outer(range(h), range(h)))/2
            self.assertAlmostEqual(np.trace(basis.T@g@basis), expected*(1-.25**2))

    def test_unpadded_physics(self):
        rng = np.random.default_rng(898)
        actions = rng.uniform(-2, 2, 15)
        for k in [1, 2, 4]:
            x = rng.uniform(-.5, .5, (12, 2+2*k))
            x[:, 1] = 0
            y, j = inverse.forward(x, actions)
            self.assertEqual(j.shape, (12, 16*k, 2+2*k))
            offset, c = inverse.solve(y, actions, False)
            np.testing.assert_allclose(c, 0)
            # One exact trajectory defeats the two-start heuristic. Retain it as a regression case.
            err = abs(inverse.wrap(offset-x[:, 0]))
            if k == 1:
                self.assertGreater(err[2], 2.6)
            else:
                np.testing.assert_allclose(err, 0, atol=1e-6)
            expanded = inverse.solve(y, actions, False, candidates=12)[0]
            np.testing.assert_allclose(inverse.wrap(expanded-x[:, 0]), 0, atol=1e-6)

    def test_entrywise_norm_conversion(self):
        v = np.ones(4)/2
        w = np.array([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])/2
        features = np.column_stack([np.ones(5), np.vstack([v, -v, w])])/np.sqrt(2)
        theta = np.r_[-1, v]/np.sqrt(2)
        fit = np.eye(5)
        fit[1:, 1:] -= 1.1*np.outer(v, v)
        self.assertEqual(np.linalg.matrix_rank(features), 5)
        self.assertEqual((features@fit.T@theta).argmax(), 1)
        self.assertAlmostEqual((features@theta)[1], -1.)
        self.assertAlmostEqual(2*abs(fit-np.eye(5)).max(), .55)

    def test_velocity_only(self):
        alpha = np.random.default_rng(420).uniform(-np.pi, np.pi, (256, 2))
        returns = acrobot.evaluate(np.stack([alpha, np.zeros_like(alpha)]),
                                    .03, 0., 421, velocity_only=True)
        np.testing.assert_array_equal(returns[0], returns[1])
        self.assertEqual(returns[0].mean(), -93.87890625)


if __name__ == '__main__':
    unittest.main()
