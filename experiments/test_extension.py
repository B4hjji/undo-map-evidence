"""Checks independent of the controller evaluation seeds."""
from fractions import Fraction
from itertools import product
from math import sqrt
import unittest

import gymnasium as gym
import numpy as np

import acrobot
import audit
import dependence
import inverse
import sensors


class ExtensionTests(unittest.TestCase):
    def test_exact_policy_reduction(self):
        self.assertEqual(audit.verify(), (Fraction(127413, 524288), Fraction(14536989, 67108864)))

    def test_path_likelihood(self):
        dependence.verify_likelihood()

    def test_affinity_and_bounds(self):
        b = .25
        for r in (0., .0625, .25, .5, 1.):
            for h in (2, 4, 8, 16):
                a = sqrt(1-b*b)
                g = sqrt((1-r/2)**2-(r*b/2)**2)+r*a/2
                single = a*g**(h-1)
                law = dependence.path_distribution(h, b, r)
                self.assertAlmostEqual(np.sqrt(law*law[::-1, ::-1]).sum(), single)
                risk, majority = dependence.exact(h, b, r, 8)
                self.assertLessEqual(risk, majority+1e-12)
                self.assertLessEqual(risk, .5*single**8+1e-12)
                self.assertGreaterEqual(risk, (1-sqrt(1-single**16))/2-1e-12)

    def test_dynamic_program(self):
        for r in (0., .13, .5, 1.):
            def law(path, s):
                p = (1+s*.25*path[0])/2
                for j in (1, 2):
                    p *= (1-r)*(path[j] == path[j-1])+r*(1+s*.25*path[j])/2
                return p
            risk = sum(min(law(y[:3], s)*law(y[3:], s) for s in (-1, 1))
                       for y in product((-1, 1), repeat=6))/2
            self.assertAlmostEqual(risk, dependence.exact(3, .25, r, 2)[0])

    def test_acrobot_against_gym(self):
        env = gym.make('Acrobot-v1').unwrapped
        for seed in range(8):
            env.reset(seed=seed)
            s = np.asarray(env.state, dtype=float)
            env.state = s.copy()
            for u in np.random.default_rng(seed).integers(-1, 2, 50):
                s = acrobot.advance(s, u)
                _, reward, done, _, _ = env.step(u+1)
                np.testing.assert_allclose(s, env.state, atol=1e-7, rtol=1e-7)
                self.assertEqual(done, bool(acrobot.goal(s)))
                self.assertEqual(reward, 0 if done else -1)
        env.close()

    def test_relative_feature_rotation(self):
        rng = np.random.default_rng(801)
        z = np.exp(1j*rng.normal(size=(128, 4, 16)))
        np.testing.assert_allclose(sensors.relative_features(z),
                                   sensors.relative_features(z*np.exp(1.21j)), atol=1e-12)
        zz = z.reshape(128, 2, 2, 16)
        np.testing.assert_allclose(acrobot.features(zz),
                                   acrobot.features(zz*np.exp(1j*np.array([[.6], [-.7]]))), atol=1e-6)

    def test_inverse_jacobian(self):
        rng = np.random.default_rng(888)
        u = rng.uniform(-2, 2, 15)
        x = rng.uniform(-.3, .3, (3, 10))
        _, j = inverse.forward(x, u)
        for k, eps in enumerate(np.eye(10)*1e-6):
            fd = (inverse.forward(x+eps, u)[0]-inverse.forward(x-eps, u)[0])/2e-6
            np.testing.assert_allclose(j[:, :, k], fd.reshape(3, -1), rtol=1e-5, atol=1e-7)

    def test_warp_roundtrip(self):
        x = np.linspace(-4*np.pi, 4*np.pi, 5000)
        for c in (-.35, -.1, 0., .2, .35):
            np.testing.assert_allclose(inverse.invert(x+c*np.sin(2*x), c), x, atol=1e-9)


if __name__ == '__main__':
    unittest.main()
