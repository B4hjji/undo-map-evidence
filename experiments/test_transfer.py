import itertools
import unittest

import gymnasium as gym
import numpy as np
import torch

import binary
import control
import projected
import replicate
import risk
import stopping
import transfer


class Checks(unittest.TestCase):
    def test_binary_minimax_by_enumeration(self):
        for m in range(1, 10):
            overlap = 0.
            for seq in itertools.product([0, 1], repeat=m):
                j = sum(seq)
                overlap += min(.625**j*.375**(m-j), .375**j*.625**(m-j))
            self.assertAlmostEqual(binary.risk(m, .25), overlap/2)

    def test_gram_and_bellman(self):
        for h in [2, 8, 128]:
            for sign in [-1, 1]:
                a = np.tile([-1, 1], h//2)
                m = np.column_stack([np.ones(h), sign*.25*a])/np.sqrt(2)
                np.testing.assert_allclose(m.T@m/h, np.diag([.5, .03125]), atol=1e-12)
                theta = np.array([-1, 1])/np.sqrt(2)
                for z in [-1, 1]:
                    x = np.column_stack([np.ones(h), sign*z*a])/np.sqrt(2)
                    q = x@np.diag([1, sign])@theta
                    np.testing.assert_allclose(q, (z*a-1)/2, atol=1e-12)
                    self.assertAlmostEqual(q.max(), 0.)

    def test_gym_dynamics(self):
        env = gym.make('Pendulum-v1')
        for seed in range(4):
            env.reset(seed=seed)
            a, v = env.unwrapped.state
            for u in np.random.default_rng(seed).uniform(-2, 2, 200):
                a, v, r = control.step(a, v, u)
                x, reward, _, _, _ = env.step(np.array([u]))
                np.testing.assert_allclose(x, [np.cos(a), np.sin(a), v], atol=1.e-6)
                self.assertAlmostEqual(r, reward, places=6)
        env.close()

    def test_equivariance(self):
        z = np.exp(1j*np.random.default_rng(20).normal(size=(80, 16)))
        rot = np.exp(2.57j)
        np.testing.assert_allclose(transfer.features(z*rot, True),
                                   transfer.features(z, True)*rot)
        torch.testing.assert_close(transfer.relative(z), transfer.relative(z*rot))
        net = torch.nn.Linear(32, 2)
        _, v = risk.predict(z, net)
        _, w = risk.predict(z*rot, net)
        np.testing.assert_allclose(w, v*rot, atol=1e-6)

    def test_kl_bound(self):
        self.assertAlmostEqual(risk.upper(0, 50, .01), 1-.01**(1/50))
        self.assertEqual(risk.upper(50, 50), 1.)
        self.assertTrue(.03 < risk.upper(275, 8192) < .05)

    def test_no_future_at_stop(self):
        x = np.array([[1., 4., 6., 9.], [0., 0., 0., 0.]])
        np.testing.assert_array_equal(risk.stop(x, 4.), [1, 3])
        np.testing.assert_array_equal(risk.stop(x*[[1, 1, 50, 50]], 4.), [1, 3])
        t, go = stopping.decide(np.array([[.2, .1, .3, .5, .4], [.2]*5]))
        np.testing.assert_array_equal(t, [1, 4])
        np.testing.assert_array_equal(go, [True, False])

    def test_projection_and_attenuation(self):
        a = np.tile([-1., 1.], 4)
        # Five positive and three negative draws give empirical mean 1/4.
        samples = np.array([[np.ones(8), -z*a] for z in [1]*5+[-1]*3])/np.sqrt(2)
        source = np.array([np.ones(8), .25*a])/np.sqrt(2)
        np.testing.assert_allclose(projected.estimate(source, samples),
                                   np.diag([1., -1.]), atol=1e-12)
        pooled = np.tile(source, 8) @ np.linalg.pinv(np.hstack(samples))
        np.testing.assert_allclose(pooled, np.diag([1., -1/16]), atol=1e-12)
        with self.assertRaises(ValueError):
            projected.estimate(source, samples, np.ones((8, 1))/np.sqrt(8))

    def test_mixtures(self):
        self.assertAlmostEqual(replicate.floor_at(2, [.5, .4, .1]), .3)
        self.assertAlmostEqual(replicate.floor_at(1.5, [.4, .1, .2]), .25)
        self.assertEqual(replicate.floor_at(2.5, [.1, .2, .3]), .1)


if __name__ == '__main__':
    unittest.main()
