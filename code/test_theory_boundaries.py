"""Machine checks for the exact claims and counterexamples used in the boundary audit."""

import numpy as np
from itertools import permutations


def test_candidate_refit_score_is_constant_on_left_cosets_for_arbitrary_loss():
    # Additive Z_8 with fitting subgroup {0, 2, 4, 6}. The loss table is intentionally irregular.
    group = (0, 2, 4, 6)
    loss = np.array([0.9, 0.2, 0.7, 1.3, 0.1, 2.0, 0.8, 0.6])

    def score(candidate):
        return min(loss[(correction + candidate) % 8] for correction in group)

    assert score(0) == score(2) == score(4) == score(6)
    assert score(1) == score(3) == score(5) == score(7)


def test_profiled_score_factors_through_double_cosets_with_object_symmetry():
    # S3 acts on an object whose stabilizer is S={e,(12)}. The nuisance group
    # N={e,(01)} acts from the left. Candidate classes are N\G/S, not merely
    # left cosets N\G.
    elements = tuple(permutations(range(3)))
    identity = (0, 1, 2)

    def compose(left, right):
        return tuple(left[right[index]] for index in range(3))

    nuisance = (identity, (1, 0, 2))
    stabilizer = (identity, (0, 2, 1))

    def object_state(candidate):
        return frozenset(compose(candidate, symmetry) for symmetry in stabilizer)

    states = sorted({object_state(item) for item in elements}, key=lambda value: sorted(value))
    loss = {state: value for state, value in zip(states, (0.8, 0.1, 1.7))}

    def score(candidate):
        return min(loss[object_state(compose(correction, candidate))]
                   for correction in nuisance)

    for candidate in elements:
        double_coset = {compose(compose(left, candidate), right)
                        for left in nuisance for right in stabilizer}
        assert len({score(item) for item in double_coset}) == 1

    # Right multiplication by a nontrivial object symmetry is invisible even
    # though it is not captured by the nuisance left coset of identity.
    symmetry_candidate = stabilizer[1]
    assert symmetry_candidate not in nuisance
    assert object_state(identity) == object_state(symmetry_candidate)
    assert score(identity) == score(symmetry_candidate)


def test_global_same_group_anchor_fit_has_zero_heldout_leakage_operator():
    rng = np.random.RandomState(4)
    basis_anchor = rng.normal(size=(20, 6))
    basis_heldout = rng.normal(size=(12, 6))
    leakage = basis_heldout - basis_heldout @ np.linalg.pinv(basis_anchor) @ basis_anchor
    assert np.linalg.norm(leakage) < 1e-10


def test_disjoint_local_nuisance_retains_heldout_action_jacobian():
    rng = np.random.RandomState(5)
    action_anchor = rng.normal(size=(15, 3))
    action_heldout = rng.normal(size=(10, 3))
    nuisance_anchor = rng.normal(size=(15, 4))
    nuisance_heldout = np.zeros((10, 4))
    leakage = action_heldout - nuisance_heldout @ np.linalg.pinv(nuisance_anchor) @ action_anchor
    assert np.array_equal(leakage, action_heldout)


def cube_surface_gramian(grid_size=11):
    values = np.linspace(-1.0, 1.0, grid_size)
    points, normals = [], []
    for axis in range(3):
        other = [item for item in range(3) if item != axis]
        for sign in (-1.0, 1.0):
            for first in values:
                for second in values:
                    point = np.zeros(3)
                    point[axis] = sign
                    point[other] = (first, second)
                    normal = np.zeros(3)
                    normal[axis] = sign
                    points.append(point)
                    normals.append(normal)
    points, normals = np.asarray(points), np.asarray(normals)
    rows = np.concatenate((normals, np.cross(points, normals)), axis=1)
    return rows.T @ rows / len(rows), points


def test_gramian_nullspace_is_not_the_full_discrete_symmetry_group():
    gramian, points = cube_surface_gramian()
    # No infinitesimal rigid direction is invisible on a cube's full surface.
    assert np.linalg.eigvalsh(gramian).min() > 0.05
    # Yet a 90-degree rotation is an exact, finite set symmetry on the sampled grid.
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    rotated = points @ rotation.T
    distance = np.linalg.norm(rotated[:, None, :] - points[None, :, :], axis=-1)
    assert distance.min(axis=1).max() < 1e-12


def test_centroid_is_exactly_blind_to_rotation_about_the_centroid():
    rng = np.random.RandomState(6)
    points = rng.normal(size=(100, 3))
    center = points.mean(0)
    angle = 0.7
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                         [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    rotated = (points - center) @ rotation.T + center
    assert np.linalg.norm(rotated.mean(0) - center) < 1e-12
