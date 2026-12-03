import numpy as np

from geocheck import apply_T, apply_sim, umeyama


def _transform(angle, translation):
    c, s = np.cos(angle), np.sin(angle)
    transform = np.eye(4)
    transform[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    transform[:3, 3] = translation
    return transform


def _sim3_refit_residual(candidate, source, observed):
    transported = apply_T(candidate, source)
    scale, rotation, translation = umeyama(transported, observed)
    return float(np.mean(np.linalg.norm(
        apply_sim(scale, rotation, translation, transported) - observed, axis=1)))


def _translation_refit_residual(candidate, source, observed):
    transported = apply_T(candidate, source)
    translation = observed.mean(0) - transported.mean(0)
    return float(np.mean(np.linalg.norm(transported + translation - observed, axis=1)))


def test_same_group_refit_is_candidate_invariant_even_with_noise():
    rng = np.random.RandomState(17)
    source = rng.normal(size=(80, 3)) * np.array([1.0, 0.5, 0.2])
    truth = _transform(0.35, [0.4, -0.2, 0.1])
    observed = apply_T(truth, source) + rng.normal(0.0, 0.01, source.shape)
    candidates = [
        truth,
        _transform(-0.8, [-0.3, 0.7, -0.2]),
        _transform(1.4, [1.1, -0.5, 0.4]),
    ]
    residuals = [_sim3_refit_residual(candidate, source, observed)
                 for candidate in candidates]
    assert np.ptp(residuals) < 1e-12


def test_candidate_independent_reading_recovers_sensitivity():
    rng = np.random.RandomState(18)
    source = rng.normal(size=(80, 3)) * np.array([1.0, 0.5, 0.2])
    truth = _transform(0.35, [0.4, -0.2, 0.1])
    wrong = _transform(-0.8, [-0.3, 0.7, -0.2])
    observed = apply_T(truth, source) + rng.normal(0.0, 0.01, source.shape)
    correct = np.mean(np.linalg.norm(apply_T(truth, source) - observed, axis=1))
    incorrect = np.mean(np.linalg.norm(apply_T(wrong, source) - observed, axis=1))
    assert correct < 0.02
    assert incorrect > 0.5


def test_restricted_nuisance_does_not_absorb_rotation_outside_its_group():
    rng = np.random.RandomState(19)
    source = rng.normal(size=(80, 3)) * np.array([1.0, 0.5, 0.2])
    truth = _transform(0.35, [0.4, -0.2, 0.1])
    wrong = _transform(-0.8, [-0.3, 0.7, -0.2])
    observed = apply_T(truth, source) + rng.normal(0.0, 0.01, source.shape)
    correct = _translation_refit_residual(truth, source, observed)
    incorrect = _translation_refit_residual(wrong, source, observed)
    assert incorrect - correct > 0.2
