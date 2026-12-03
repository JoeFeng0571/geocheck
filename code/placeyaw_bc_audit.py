"""Recompute the paired PlaceAtYaw BC contrasts reported in the paper."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "placeyaw_bc_ee_full_n16.json"
SEED = 20260720
N_BOOT = 100_000


def paired_interval(left, right):
    delta = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    rng = np.random.default_rng(SEED)
    index = rng.integers(0, len(delta), size=(N_BOOT, len(delta)))
    means = delta[index].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(delta.mean()), float(lo), float(hi)


with DATA.open("r", encoding="utf-8") as handle:
    payload = json.load(handle)

cert = payload["per_seed"]["cert"]
for key in ("cent", "all", "random", "clean"):
    mean, lo, hi = paired_interval(cert, payload["per_seed"][key])
    print(f"cert_minus_{key}: mean={mean:+.9f}, ci=[{lo:+.9f},{hi:+.9f}]")
