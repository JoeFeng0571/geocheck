"""Apply the three documented patches to the OVE6D working copy on the box.

Patch 1 (already applied earlier, verified here): lib/geometry.py selem->footprint —
scikit-image API rename, identical semantics (environment port).
Patch 2 (instrumentation, observation-only): evaluation/utils.py records the
per-hypothesis selection-statistic vectors and selected indices into pose_ret. No
selection or scoring line is altered.
Patch 3 (the preregistered repair family): evaluation/pplane_ICP.py gains a module flag
TRANSLATION_ONLY (default False). When set, the solved 6-vector's rotation components are
zeroed immediately after the least-squares solve, before the transformation is composed.
Decision path untouched.

Each patch is idempotent and verified; the script prints a unified summary and fails loudly
if any anchor line is missing.
"""
import re
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/ove6d_derisk/ove6d")


def patch_file(path, replacements, name):
    text = path.read_text()
    changed = False
    for old, new in replacements:
        if new in text:
            continue  # already applied
        if old not in text:
            print(f"FAIL {name}: anchor not found: {old[:70]!r}")
            sys.exit(1)
        text = text.replace(old, new, 1)
        changed = True
    path.write_text(text)
    print(f"OK {name} ({'applied' if changed else 'already present'})")


# --- patch 1 verification only ---
geometry = (ROOT / "lib/geometry.py").read_text()
assert "footprint=morphology.disk" in geometry, "patch 1 missing"
print("OK patch1 selem->footprint (verified)")

# --- patch 2: instrumentation in utils.py ---
patch_file(ROOT / "evaluation/utils.py", [
    (
        "        obj_raw_R = raw_est_Rs[best_topk_raw_idx]\n"
        "        obj_raw_t = raw_est_ts[best_topk_raw_idx]\n"
        "        obj_score = estimated_scores[best_topk_raw_idx]\n"
        "        raw_select_cost = time.time() - postp_timer",
        "        obj_raw_R = raw_est_Rs[best_topk_raw_idx]\n"
        "        obj_raw_t = raw_est_ts[best_topk_raw_idx]\n"
        "        obj_score = estimated_scores[best_topk_raw_idx]\n"
        "        raw_select_cost = time.time() - postp_timer\n"
        "        pose_ret['rawk_errors'] = topk_raw_errors.detach().cpu()  # instrumentation\n"
        "        pose_ret['rawk_sel_idx'] = int(best_topk_raw_idx)  # instrumentation",
    ),
    (
        "            obj_icpk_R = icp_est_Rs[best_topk_icp_idx]\n"
        "            obj_icpk_t = icp_est_ts[best_topk_icp_idx]\n"
        "            obj_icpk_score = estimated_scores[best_topk_icp_idx]\n"
        "            icpk_select_cost = time.time() - postp_timer",
        "            obj_icpk_R = icp_est_Rs[best_topk_icp_idx]\n"
        "            obj_icpk_t = icp_est_ts[best_topk_icp_idx]\n"
        "            obj_icpk_score = estimated_scores[best_topk_icp_idx]\n"
        "            icpk_select_cost = time.time() - postp_timer\n"
        "            pose_ret['icpk_errors'] = topk_icp_errors.detach().cpu()  # instrumentation\n"
        "            pose_ret['icpk_sel_idx'] = int(best_topk_icp_idx)  # instrumentation",
    ),
], "patch2 utils instrumentation")

# --- patch 3: translation-only repair flag in pplane_ICP.py ---
patch_file(ROOT / "evaluation/pplane_ICP.py", [
    (
        "def estimate_rigid_body_transformation(pcfix, pcmov):",
        "TRANSLATION_ONLY = False  # preregistered repair flag; default off\n\n\n"
        "def estimate_rigid_body_transformation(pcfix, pcmov):",
    ),
    (
        "    x = torch.clamp(x, torch.tensor(-0.5, device=pcfix.device),  torch.tensor(0.5, device=pcfix.device))",
        "    x = torch.clamp(x, torch.tensor(-0.5, device=pcfix.device),  torch.tensor(0.5, device=pcfix.device))\n"
        "    if TRANSLATION_ONLY:  # preregistered repair: excise rotational correction\n"
        "        x = x.clone(); x[0:3] = 0.0",
    ),
], "patch3 translation-only repair")

# --- patch 4: environment port — CPU tensors indexed by a CUDA index tensor ---
# torch 1.8 (the authors' pin) permitted this; torch >= 1.13 raises. Moving the *index*
# to CPU is semantically identical: same gather, same values, same order.
patch_file(ROOT / "evaluation/utils.py", [
    (
        "    estimated_scores = best_obj_cosim_scores[topK_cosim_idxes]#.detach().cpu()\n"
        "    retrieved_codebook_R = obj_codebook_Rs[topK_cosim_idxes].clone()    # K x 3 x 3\n"
        "    top_codebook_z_maps = obj_codebook_Z_map[topK_cosim_idxes, ...]",
        "    estimated_scores = best_obj_cosim_scores[topK_cosim_idxes]#.detach().cpu()\n"
        "    _topk_idx_cpu = topK_cosim_idxes.cpu()  # env port: torch>=1.13 device rule\n"
        "    retrieved_codebook_R = obj_codebook_Rs[_topk_idx_cpu].clone()    # K x 3 x 3\n"
        "    top_codebook_z_maps = obj_codebook_Z_map[_topk_idx_cpu, ...]",
    ),
], "patch4 env-port device indexing")

# --- patch 5: environment port — numpy 2 returns complex dtype from np.linalg.eig ---
# The input is a batch of covariance matrices (symmetric PSD), so the eigenvalues are real
# by construction; numpy 2 nonetheless returns complex128 with an *exactly zero* imaginary
# part (verified on this box: max|imag| == 0.0), and torch's topk has no ComplexFloat
# kernel. Taking the real part reproduces the authors' pinned-stack behaviour exactly.
patch_file(ROOT / "evaluation/pplane_ICP.py", [
    (
        "        eig_vals, eig_vecs = np.linalg.eig(batch_C.detach().cpu().numpy())\n"
        "        eig_vals = torch.tensor(eig_vals).to(self.device)\n"
        "        eig_vecs = torch.tensor(eig_vecs).to(self.device)",
        "        eig_vals, eig_vecs = np.linalg.eig(batch_C.detach().cpu().numpy())\n"
        "        eig_vals = torch.tensor(np.real(eig_vals)).to(self.device)  # env port: numpy2 dtype\n"
        "        eig_vecs = torch.tensor(np.real(eig_vecs)).to(self.device)  # imag part is exactly 0",
    ),
], "patch5 env-port complex eig dtype")

# --- patch 6: environment port — selection index device (same class as patch 4) ---
# `estimated_scores` is returned on CPU by the rotation-estimation stage while the
# selection argmax lives on GPU. torch >= 1.13 forbids CPU-tensor[CUDA-index]; a CPU index
# is legal against both CPU and CUDA tensors, so moving the index is the safe direction and
# leaves every selected value identical.
patch_file(ROOT / "evaluation/utils.py", [
    (
        "        _, best_topk_raw_idx = torch.topk(-topk_raw_errors, k=1)",
        "        _, best_topk_raw_idx = torch.topk(-topk_raw_errors, k=1)\n"
        "        best_topk_raw_idx = best_topk_raw_idx.cpu()  # env port: torch>=1.13 device rule",
    ),
    (
        "            _, best_topk_icp_idx = torch.topk(-topk_icp_errors, k=1)",
        "            _, best_topk_icp_idx = torch.topk(-topk_icp_errors, k=1)\n"
        "            best_topk_icp_idx = best_topk_icp_idx.cpu()  # env port: torch>=1.13 device rule",
    ),
], "patch6 env-port selection index device")

# --- patch 7: corrected repair (Amendment 3) — restrict the SOLVE, not the solution ---
# Patch 3 zeroed the rotation block of the joint least-squares solution. That keeps the
# translation that was fitted to accompany a rotation, so the step belongs to neither
# family and diverges under iteration (measured: ADD 0.000, 75.7% degenerate renders).
# The estimator our monotonicity proposition is stated for re-solves inside the subfamily.
patch_file(ROOT / "evaluation/pplane_ICP.py", [
    (
        "    if TRANSLATION_ONLY:  # preregistered repair: excise rotational correction\n"
        "        x = x.clone(); x[0:3] = 0.0",
        "    if TRANSLATION_ONLY:  # Amendment 3: restricted least squares, not projection\n"
        "        x_t, _, _, _ = np.linalg.lstsq(A.detach().cpu().numpy()[:, 3:6],\n"
        "                                       b.detach().cpu().numpy(), rcond=None)\n"
        "        x = torch.tensor([0.0, 0.0, 0.0, *x_t], dtype=x.dtype, device=x.device)",
    ),
], "patch7 corrected restricted repair")

# summary hashes
import hashlib
for rel in ("lib/geometry.py", "evaluation/utils.py", "evaluation/pplane_ICP.py"):
    digest = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest().upper()[:16]
    print(f"sha256/16 {rel}: {digest}")
