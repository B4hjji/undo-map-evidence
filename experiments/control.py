"""Batched Pendulum-v1 dynamics and a full-state source policy."""
import numpy as np
import torch

DT = 0.05
PI = np.pi
NA, NV = 256, 201
TORQUES = np.linspace(-2, 2, 5)


def wrap(angle):
    return (angle + PI) % (2*PI) - PI


def step(angle, velocity, torque):
    torque = np.clip(torque, -2, 2)
    cost = wrap(angle)**2 + 0.1*velocity**2 + 0.001*torque**2
    speed = np.clip(velocity + DT * (15*np.sin(angle) + 3*torque), -8, 8)
    return angle + DT*speed, speed, -cost


def start(rng, shape):
    return rng.uniform(-PI, PI, shape), rng.uniform(-1, 1, shape)


def paths(rng, shape, actions):
    a, v = start(rng, shape)
    out = [a]
    for u in actions:
        a, v, _ = step(a, v, u)
        out.append(a)
    return np.stack(out, axis=-1)


def noise(rng, shape, sigma, rho=0.0):
    e = rng.normal(size=shape)
    if rho:
        for t in range(1, shape[-1]):
            e[..., t] = rho*e[..., t-1] + np.sqrt(1-rho**2)*e[..., t]
    return sigma*e


@torch.no_grad()
def source_policy():
    """Discounted value iteration with bilinear interpolation on a periodic grid."""
    a, v, u = np.meshgrid(np.linspace(-PI, PI, NA, endpoint=False),
                          np.linspace(-8, 8, NV), TORQUES, indexing='ij')
    a2, v2, reward = step(a, v, u)
    x = (wrap(a2) + PI)*NA/(2*PI)
    y = (v2 + 8)*(NV-1)/16
    i, j = x.astype(int), np.minimum(y.astype(int), NV-2)
    corners = []
    for di, wi in enumerate((1-(x-i), x-i)):
        for dj, wj in enumerate((1-(y-j), y-j)):
            index = ((i+di) % NA)*NV + j+dj
            corners.append((torch.from_numpy(index), torch.tensor(.98*wi*wj)))
    r = torch.from_numpy(reward)
    values = torch.zeros(NA*NV, dtype=torch.float64)
    for _ in range(200):
        q = r.clone()
        for idx, w in corners:
            q.addcmul_(values[idx], w)
        values = q.amax(-1).flatten()
    return TORQUES[q.argmax(-1).numpy()]


def act(policy, angle, velocity):
    idx = np.rint((wrap(angle)+PI)*NA/(2*PI)).astype(int) % NA
    j = np.rint((np.clip(velocity, -8, 8)+8)*(NV-1)/16).astype(int)
    return policy[idx, j]


def evaluate(policy, errors, sigma, rho, warp, seed, episodes=6):
    """errors[method, seed] = true offset minus estimate. Common exogenous draws."""
    rng = np.random.default_rng(seed)
    shape = (errors.shape[1], episodes)
    a, v = start(rng, shape)
    e = noise(rng, shape+(200,), sigma, rho)
    total = np.zeros(errors.shape + (episodes,))
    prev = None
    for t in range(200):
        obs = a + warp*np.sin(2*a) + e[..., t] + errors[..., None]
        speed = 0.0 if prev is None else wrap(obs-prev)/DT
        u = act(policy, obs, speed)
        a, v, reward = step(a, v, u)
        total += reward
        prev = obs
    return total.mean(axis=-1)


def full_state_return(policy, seed, n=512):
    a, v = start(np.random.default_rng(seed), (n,))
    score = np.zeros(n)
    for _ in range(200):
        a, v, r = step(a, v, act(policy, a, v))
        score += r
    return score.mean()
