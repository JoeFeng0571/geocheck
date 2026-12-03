"""Pure helpers for the frozen ITODD deprivileged confirmation."""

import hashlib

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.spatial import cKDTree

from rrc2020_reconstruction_quality import apply_similarity, ransac_similarity, robust_extent
from run_tyol_replication import frozen_scores


MODEL_SIZE = 518
AREA_RANGE = (0.02, 0.30)
MASK_VARIANTS = ("raw", "erode3", "erode7", "dilate3", "dilate7")


def stable_seed(value):
    return int.from_bytes(hashlib.sha256(str(value).encode("utf-8")).digest()[:4], "little")


def quantile_adjacent_pairs(image_ids):
    image_ids = sorted(set(int(item) for item in image_ids))
    if len(image_ids) < 2:
        return []
    pairs = []
    for fraction in (0.20, 0.40, 0.60, 0.80):
        index = min(len(image_ids) - 2, int(np.floor(fraction * (len(image_ids) - 1))))
        pair = (image_ids[index], image_ids[index + 1])
        if pair not in pairs:
            pairs.append(pair)
    return pairs


def select_automatic_proposal(proposals, image_shape):
    height, width = image_shape[:2]
    area = float(height * width)
    center = np.array([0.5 * width, 0.5 * height])
    qualified = []
    for index, proposal in enumerate(proposals):
        mask = np.asarray(proposal["segmentation"], dtype=bool)
        if mask.shape != (height, width):
            continue
        fraction = float(mask.sum() / area)
        yy, xx = np.where(mask)
        if not (AREA_RANGE[0] <= fraction <= AREA_RANGE[1]) or len(xx) == 0:
            continue
        if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
            continue
        distance = float(np.linalg.norm(np.array([xx.mean(), yy.mean()]) - center))
        key = (-float(proposal.get("predicted_iou", 0.0)),
               -float(proposal.get("stability_score", 0.0)), distance, index)
        qualified.append((key, index, mask))
    if not qualified:
        raise ValueError("no automatic proposal passes the frozen support rules")
    key, index, mask = min(qualified, key=lambda item: item[0])
    return mask, {"proposal_index": int(index), "area_fraction": float(mask.mean()),
                  "selection_key": [float(item) for item in key[:-1]] + [int(key[-1])]}


def mask_variants(mask):
    mask = np.asarray(mask, dtype=bool)
    return {
        "raw": mask,
        "erode3": binary_erosion(mask, iterations=3),
        "erode7": binary_erosion(mask, iterations=7),
        "dilate3": binary_dilation(mask, iterations=3),
        "dilate7": binary_dilation(mask, iterations=7),
    }


def resize_mask(mask, shape=(MODEL_SIZE, MODEL_SIZE)):
    return cv2.resize(np.asarray(mask, np.uint8), (shape[1], shape[0]),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def mutual_sift_matches(first, second, excluded, ratio=0.75):
    gray0 = cv2.cvtColor(first, cv2.COLOR_RGB2GRAY)
    gray1 = cv2.cvtColor(second, cv2.COLOR_RGB2GRAY)
    allowed = (~np.asarray(excluded, bool)).astype(np.uint8) * 255
    sift = cv2.SIFT_create()
    kp0, desc0 = sift.detectAndCompute(gray0, allowed)
    kp1, desc1 = sift.detectAndCompute(gray1, allowed)
    if desc0 is None or desc1 is None or len(desc0) < 2 or len(desc1) < 2:
        return np.empty((0, 2), int)
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def accepted(left, right):
        result = {}
        for pair in matcher.knnMatch(left, right, k=2):
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                result[pair[0].queryIdx] = pair[0].trainIdx
        return result

    forward, reverse = accepted(desc0, desc1), accepted(desc1, desc0)
    pairs = [(left, right) for left, right in forward.items() if reverse.get(right) == left]
    if not pairs:
        return np.empty((0, 2), int)
    coordinates = []
    for left, right in pairs:
        x0, y0 = kp0[left].pt
        x1, y1 = kp1[right].pt
        coordinates.append((int(round(y0)), int(round(x0)), int(round(y1)), int(round(x1))))
    return np.asarray(coordinates, dtype=int)


def fit_predicted_weld(images, points, confidence, target_masks, seed):
    excluded = np.asarray(target_masks[0], bool) | np.asarray(target_masks[1], bool)
    matches = mutual_sift_matches(images[0], images[1], excluded)
    if len(matches) == 0:
        return {"pass": False, "reason": "no_mutual_matches", "match_count": 0}, None
    h, w = points.shape[1:3]
    matches[:, [0, 2]] = np.clip(matches[:, [0, 2]], 0, h - 1)
    matches[:, [1, 3]] = np.clip(matches[:, [1, 3]], 0, w - 1)
    source = points[0, matches[:, 0], matches[:, 1]]
    target = points[1, matches[:, 2], matches[:, 3]]
    conf0 = confidence[0, matches[:, 0], matches[:, 1]]
    conf1 = confidence[1, matches[:, 2], matches[:, 3]]
    finite = (np.isfinite(source).all(1) & np.isfinite(target).all(1)
              & np.isfinite(conf0) & np.isfinite(conf1))
    source, target, matches = source[finite], target[finite], matches[finite]
    if len(source):
        finite_conf = (conf0[finite] >= np.median(conf0[finite])) & (conf1[finite] >= np.median(conf1[finite]))
        source, target, matches = source[finite_conf], target[finite_conf], matches[finite_conf]
    checker = ((matches[:, 0] // 28 + matches[:, 1] // 28 + seed) % 2) == 0
    anchor, heldout = np.where(checker)[0], np.where(~checker)[0]
    record = {"match_count": int(len(matches)), "anchor_count": int(len(anchor)),
              "heldout_count": int(len(heldout))}
    if len(anchor) < 80 or len(heldout) < 80:
        return {**record, "pass": False, "reason": "insufficient_split_support"}, None
    extent = robust_extent(target)
    try:
        transform, inlier = ransac_similarity(source[anchor], target[anchor], seed,
                                               0.03 * extent, iterations=160)
    except (ValueError, np.linalg.LinAlgError) as error:
        return {**record, "pass": False, "reason": f"fit:{type(error).__name__}"}, None
    residual = np.linalg.norm(apply_similarity(transform, source[heldout]) - target[heldout], axis=1)
    normalized = float(np.median(residual) / extent)
    scale = float(transform[0])
    passed = len(inlier.nonzero()[0]) >= 40 and normalized <= 0.03 and 0.5 <= scale <= 2.0
    return {**record, "anchor_inlier_count": int(inlier.sum()), "scene_extent": extent,
            "scale": scale, "heldout_normalized_residual": normalized,
            "pass": bool(passed)}, transform


def object_cloud(points, confidence, mask, cap, seed):
    mask = np.asarray(mask, bool)
    finite = np.isfinite(points).all(-1) & np.isfinite(confidence) & mask
    values = confidence[finite]
    if len(values):
        finite &= confidence >= np.median(values)
    cloud = np.asarray(points[finite], np.float64)
    raw_count = len(cloud)
    if len(cloud) > cap:
        cloud = cloud[np.random.RandomState(seed).choice(len(cloud), cap, replace=False)]
    return cloud, raw_count


def rotate_centered(points, axis, degrees):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    if axis == "x":
        rotation = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    elif axis == "y":
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    elif axis == "z":
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    else:
        raise ValueError("axis must be x, y, or z")
    center = np.mean(points, axis=0)
    return (points - center) @ rotation.T + center


def score_pair(source, target):
    correct = frozen_scores(source, target)
    correct["candidate_refit"] = correct["dense"]
    rows = []
    for axis in "xyz":
        for degrees in (-20.0, 20.0):
            wrong = frozen_scores(rotate_centered(source, axis, degrees), target)
            wrong["candidate_refit"] = correct["candidate_refit"]
            rows.append({"axis": axis, "degrees": degrees,
                         "correct": correct.copy(), "wrong": wrong})
    return rows


def tie_correct(correct, wrong):
    tolerance = 1e-10 + 1e-6 * max(abs(float(correct)), abs(float(wrong)))
    return 1.0 if correct < wrong - tolerance else 0.5 if abs(correct - wrong) <= tolerance else 0.0

