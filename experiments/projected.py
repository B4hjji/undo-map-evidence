"""Estimate a linear undo map after projecting onto a known temporal basis."""
import numpy as np


def estimate(source, trajectories, basis=None):
    """source[dS,H], trajectories[n,dT,H], orthonormal basis[H,r]."""
    target = np.mean(trajectories, axis=0)
    if basis is None:
        # Valid if the true map is injective and expected target features span dT.
        _, _, vh = np.linalg.svd(source, full_matrices=False)
        basis = vh[:np.linalg.matrix_rank(source)].T
    compressed = target @ basis
    if np.linalg.matrix_rank(compressed) < len(target):
        raise ValueError('Insufficient target coverage in this basis')
    return (source @ basis) @ np.linalg.pinv(compressed)
