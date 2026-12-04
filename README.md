# Code and Data Supplement

Complete experiment code for every study reported in the main paper and the technical
appendix. Each entry below names the paper location and the files that produce it.

Contains no credentials, keys, tokens, host names, or author-identifying strings; the
bundle is rebuilt by a script that refuses to write if any such pattern is found.

## Experiment index

### Theory: machine checks for Prop 1-3, double coset, restriction monotonicity
*Paper: Sec 3, Supp 3*

- `code/test_theory_boundaries.py`  (sha256 `d8210f7cab52301f`)
- `code/test_refit_invariance.py`  (sha256 `91cc9d8355d08cfa`)
- `code/orbit_bounds.py`  (sha256 `8754254b64f71595`)
- `code/geocheck.py`  (sha256 `09bda7115ca6d8fc`)
- `code/test_geocheck.py`  (sha256 `92da5b8bc3a4f8ea`)

### T-LESS frozen real-RGBD test
*Paper: Sec 4.1, 5.1*

- `code/run_tless_boundary.py`  (sha256 `0d707e2a9f9049d8`)
- `code/analyze_tless_boundary.py`  (sha256 `4a83a2137af1611c`)
- `code/test_tless_boundary.py`  (sha256 `0ee7b61c74d07ae1`)

### TYO-L independent replication
*Paper: Sec 4.1, 5.1*

- `code/run_tyol_replication.py`  (sha256 `72b7a40bf6684808`)
- `code/analyze_tyol_replication.py`  (sha256 `3a95c52e19a2b9f1`)
- `code/test_tyol_replication.py`  (sha256 `91e0ba9fe424df39`)

### T-LESS SAM2 mask-deprivileged sensitivity
*Paper: Sec 5.2, Supp 14*

- `code/tless_sam2_precheck.py`  (sha256 `a7576fe6959c3e8d`)
- `code/tless_sam2_arm.py`  (sha256 `5d9e4f0118b4a6f4`)
- `code/tless_sam2_region_audit.py`  (sha256 `e53fe703bce1b74b`)
- `code/analyze_tless_sam2_sensitivity.py`  (sha256 `2ea8cb476249b224`)

### ITODD deprivileged confirmation (premise stop)
*Paper: Sec 5.5*

- `code/run_itodd_deprivileged.py`  (sha256 `520baf0f1dabdb27`)
- `code/itodd_deprivileged_core.py`  (sha256 `f301dd48f8671b87`)
- `code/test_itodd_deprivileged_core.py`  (sha256 `17b58b3d98f76324`)
- `code/test_run_itodd_deprivileged.py`  (sha256 `d19904759657b9fa`)

### OVE6D optimizer-strength dose ladder
*Paper: Sec 5.6*

- `code/analyze_ove6d_dose.py`  (sha256 `26c5006ce676989f`)
- `code/ove6d_dose_runner.py`  (sha256 `c1a9cdb9fa031c8c`)
- `code/ove6d_apply_patches.py`  (sha256 `c01be992041d2027`)
- `code/ove6d_build_codebook.py`  (sha256 `7afc8a8a290c8a80`)

### Off-the-shelf SimpleICP refit collapse artifact
*Paper: Abstract and Sec 1 (seven-hypothesis tie), Supp 3.2*

- `code/offtheshelf_refit_audit.py`  (sha256 `3819ff641726cce4`)
- `code/results_20260721_offtheshelf_refit.json`  (sha256 `927674ddaddecd47`)  -- artifact named in Supp 3.2
- `code/test_offtheshelf_refit_audit.py`  (sha256 `94956bd080033530`)

### Six-class verifiability predictor (failed factorial)
*Paper: Sec 4.3, 5.5*

- `code/run_route_b_factorial.py`  (sha256 `13b8fcd2aa134bd3`)
- `code/analyze_route_b_factorial.py`  (sha256 `d9fbdbbab6516d95`)
- `code/test_route_b_factorial.py`  (sha256 `5b920274da46c17f`)
- `code/boundary_predictor.py`  (sha256 `93f51432157992bd`)
- `code/test_boundary_predictor.py`  (sha256 `da6dfa19f0014770`)
- `code/build_boundary_map.py`  (sha256 `a633ae8db9920294`)
- `code/test_build_boundary_map.py`  (sha256 `f92c6c17a7e5c41a`)

### Threshold transfer + prevalence-limited power
*Paper: Sec 5.5*

- `code/analyze_local_sensitivity.py`  (sha256 `43788bff5f289055`)
- `code/results_20260720_local_sensitivity.json`  (sha256 `996cb41387539a88`)  -- artifact named in Supp 21
- `code/safety_power.py`  (sha256 `f568d3a4c1323cbb`)
- `code/test_safety_power.py`  (sha256 `aaf65b2eadf0f716`)

### Natural robot rollout audits (opaque containment, visible support)
*Paper: Sec 4.3, 5.4*

- `code/analyze_v3_deployable_real.py`  (sha256 `cdb107e1b36ce3b0`)
- `code/analyze_v3_freespace_bootstrap.py`  (sha256 `09cc97ba66e0cc54`)
- `code/analyze_v3_selfcam_conformal.py`  (sha256 `f2a3cd1b447b11da`)
- `code/analyze_v3_strong_heuristic.py`  (sha256 `389a2268962863f5`)
- `code/analyze_v3_availability.py`  (sha256 `4571d88afa9fecdf`)
- `code/analyze_v2_evidence.py`  (sha256 `5c27862ed526e70c`)
- `code/audit_v2_occlusion.py`  (sha256 `bd7882bed53d3282`)
- `code/audit_v2_correspondence.py`  (sha256 `a2f88a75a082e146`)
- `code/audit_v2_hierarchical.py`  (sha256 `e9f539e9cb285459`)
- `code/audit_v2_synthetic.py`  (sha256 `207c5ed088f4c4ef`)
- `code/audit_v2_cached_real.py`  (sha256 `05f74944c942f0d0`)
- `code/audit_v3_glrt_real.py`  (sha256 `76f5cfed449e0f2e`)
- `code/audit_v3_glrt_synthetic.py`  (sha256 `ecf81803408b7507`)
- `code/test_v3_real.py`  (sha256 `338f8b06b36c6dea`)
- `code/test_v3_freespace.py`  (sha256 `52969fcc60a3eb65`)

### PlaceAtYaw task, demonstration pool and certificate
*Paper: Sec 4.2, 5.3*

- `code/placeyaw_pool.py`  (sha256 `875be1e7e4c06341`)
- `code/placeyaw_cert.py`  (sha256 `dc92a9dae2ba905f`)
- `code/placeyaw_record.py`  (sha256 `b21341b404fe8fde`)
- `code/placeyaw_convert.py`  (sha256 `3c7539fddb157db5`)
- `code/placeyaw_gate.py`  (sha256 `64042186bb2e432b`)
- `code/placeyaw_diag.py`  (sha256 `f42f73d1bf139f29`)
- `code/placeyaw_act.py`  (sha256 `e059673654957310`)

### PlaceAtYaw downstream behavioural cloning + yaw dose sweep
*Paper: Sec 5.3*

- `code/placeyaw_bc.py`  (sha256 `3ceb6d7dc89a8f2b`)
- `code/placeyaw_bc_ee.py`  (sha256 `33fa0a28524f4186`)
- `code/placeyaw_bc_ee_full_s9_16.json`  (sha256 `3662597e89731641`)  -- prospective seeds 9-16, named in Supp 9.3
- `code/placeyaw_bc_bias.py`  (sha256 `2037f3d9740f2498`)
- `code/placeyaw_bc_audit.py`  (sha256 `e0a04ab72ddc9c1b`)
- `code/placeyaw_bc_grade.py`  (sha256 `3f3dcfd8a674d719`)
- `code/placeyaw_bc_grade2.py`  (sha256 `64ae52b084240337`)
- `code/placeyaw_dose.py`  (sha256 `e86e7b3d2b19845b`)
- `code/placeyaw_audit_conv.py`  (sha256 `d9b3489f857947d8`)

### Official Demo-SCORE comparator
*Paper: Sec 5.3, Supp 9.5*

- `code/placeyaw_demoscore_official.py`  (sha256 `75441e0fb5088ec1`)
- `code/test_placeyaw_demoscore_official.py`  (sha256 `033da67186abcff9`)

### Goal-conditioned curator control (G0 placebo / G1 goal / G2 full obs)
*Paper: Sec 5.3, Supp 9.6*

- `code/placeyaw_goalcond.py`  (sha256 `3fba9f17d71a0656`)

### Natural rollout data gate (RGB-only, no GT geometry/masks/labels read)
*Paper: Sec 4.3, 5.4*

- `code/autodl_v3_freespace_real.py`  (sha256 `567339a8a6b0143a`)
- `code/autodl_v3_freespace_pi3.py`  (sha256 `bcb732754c63e7cb`)
- `code/autodl_v3_freespace_gate.py`  (sha256 `0fd1daab51491199`)
- `code/autodl_v3_pi3_camera_probe.py`  (sha256 `a285696ad84d06cb`)

### Merged-object contamination stress test
*Paper: Supp 9.4*

- `code/multimover_contam.py`  (sha256 `71e7980e519f72c7`)

### Composite blind spot counterexample
*Paper: Supp, Additional Limitations*

- `code/composite_blindspot.py`  (sha256 `4ae62a847d55f5d2`)

### Readout cost microbenchmark (frozen TYO-L readouts, 600 points)
*Paper: Supp, Frozen Score Definitions*

- `code/benchmark_readouts.py`  (sha256 `dca4e40feac5665f`)

### Capacity sweep locating the G1 anomaly (post-hoc diagnostic)
*Paper: Supp 9.6*

- `code/placeyaw_capacity.py`  (sha256 `fe312625e68fcd94`)

### Real-failure census over robot pools
*Paper: Sec 5.4*

- `code/rh20t_census.py`  (sha256 `c60a64d0447210e0`)
- `code/rh20t_scan.py`  (sha256 `daf5852badaa868b`)

### Run manifest / provenance recording (argument redaction)
*Paper: Supp*

- `code/run_manifest.py`  (sha256 `5c651452ccbda662`)
- `code/test_run_manifest.py`  (sha256 `1cc2902e2ab20407`)

### T-LESS RGB-only sensitivity (rebuttal; predicted depth, camera and masks)
*Paper: Sec 5.2, Supp "RGB-Only Sensitivity on T-LESS"*

- `code/tless_rgbonly_arm.py`  (sha256 `b5fc7bea860384e2`)
- `code/analyze_tless_rgbonly.py`  (sha256 `e672593c35b3d55f`)

Both scripts were edited after the protocol's hash record
(`protocols/PROTOCOL_TLESS_RGBONLY_20261025.sha256`) and before the reported outputs, as
disclosed in the supplement; the hashes above identify the released versions that produced them.

### Proposition 3: spherical t-design construction (numerical check)
*Paper: Sec 3, Prop 3*

- `code/prop3_orbit_tdesign.py`  (sha256 `1ed9a6b56608d8b5`)  (exploratory, no protocol)
- `code/prop3_orbit_tdesign_results.json`  (sha256 `5f9934cd9f2cfdfb`)

### AlignPose post-refinement selector collapse
*Paper: Sec 5.6*

- `code/alignpose_collapse.py`  (sha256 `bc7c48a9a59e5c2a`)
- `code/alignpose_noise.py`  (sha256 `66342e9dac167186`)
- `code/alignpose_analyze.py`  (sha256 `57251cd71218d9f9`)
- `code/alignpose_probe.py`  (sha256 `7426f00d99e169cc`)

Default paths point to a cloud container (`/root/autodl-tmp`); override with the
`ALIGNPOSE` and `BOP_PATH` environment variables or the command-line arguments.

### Fine-angle resolution sensitivity (10 degrees)
*Paper: Sec 5.2, Supp 16*

- `code/run_fine_angle.py`  (sha256 `4976e2313282a0e9`)

### Stabilizer measurement (symmetry-axis versus generic rotation)
*Paper: Sec 5.2, Supp 17*

- `code/measure_stabilizer_blindness.py`  (sha256 `dbe631d01097e00f`)

### Shared modules
*Paper: none directly*

Scripts above import helpers from these files. The experiments they were first written for
are not reported in the paper.

- `code/run_dexycb_boundary.py`  (sha256 `bed0869afd88816d`)
- `code/analyze_dexycb_boundary.py`  (sha256 `f4fee270dff412f0`)
- `code/geocheck_select.py`  (sha256 `7fea1707c87af4e6`)
- `code/geocheck_atlas.py`  (sha256 `cb185ba169fe117d`)
- `code/render_controlled.py`  (sha256 `d16194e5046fc1f0`)
- `code/rrc2020_reconstruction_quality.py`  (sha256 `fe2d12eab50cf6ea`)
- `code/qualify_rrc2020_archive.py`  (sha256 `ad85b72814b3a8d3`)

### Figures
*Paper: Fig 1-3 (main), supplementary PlaceAtYaw figure*

- `code/fig_heldout_mechanism.py`  (sha256 `7e9bfbd4988b4acc`)  -- Fig 1
- `code/fig_moment_hierarchy.py`  (sha256 `06ec544b702637ce`)  -- Fig 2
- `code/make_fig_alignpose.py`  (sha256 `bdf15606b7a32512`)  -- Fig 3; reads
  `code/results_alignpose_ap_full_analysis.json` (sha256 `902f251caacf3cb6`, the AlignPose
  analysis file listed in the supplement)
- `code/fig_placeyaw_boundary.py`  (sha256 `243a7e25d4c2de69`)

Figures are drawn at their printed width, so every in-figure label is at least 9 pt as AAAI
requires. Run the scripts from `code/` after creating a `figs/` folder there.

## Frozen protocols and amendments

Preregistrations referenced by the paper, in the state they were frozen.

- `protocols/PREREG_PLACEYAW_GOALCOND_20260721.md`
- `protocols/PREREG_GOALCOND_CAPACITY_20260721.md`
- `protocols/PREREG_PLACEYAW_DEMOSCORE_20260721.md`
- `protocols/PREREG_OVE6D_DEGRADATION_20260720.md`
- `protocols/PREREG_OVE6D_AMENDMENT_1_20260720.md`
- `protocols/PREREG_OVE6D_AMENDMENT_2_20260720.md`
- `protocols/PREREG_OVE6D_AMENDMENT_3_20260720.md`
- `protocols/PREREG_ITODD_DEPRIVILEGED_CONFIRMATION_20260721.md`
- `protocols/PREREG_HB_REPLICATION_20260720.md`
- `protocols/SENSITIVITY_PROTOCOL_TLESS_SAM2_20260720.md`
- `protocols/SENSITIVITY_PROTOCOL_TLESS_SAM2_AMENDMENT_1_20260720.md`
- `protocols/AMENDMENT_PLACEYAW_DEMOSCORE_SOURCE_HASH_20260720.md`
- `protocols/AMENDMENT_ITODD_ANALYSIS_TOTALITY_20260720.md`
- `protocols/PREREG_TLESS_EXTERNAL_BOUNDARY_20260720.md`
- `protocols/PREREG_TLESS_AMENDMENT_1_20260720.md`
- `protocols/TLESS_EXTERNAL_CODE_FREEZE_20260720.md`
- `protocols/PREREG_TYOL_EXTERNAL_REPLICATION_20260720.md`
- `protocols/TYOL_EXTERNAL_CODE_FREEZE_20260720.md`
- `protocols/TYOL_EXECUTION_FREEZE_20260720.md`
- `protocols/PROTOCOL_TLESS_RGBONLY_20261025.md` (+ `.sha256` freeze record)
- `protocols/PREREG_FINE_ANGLE_20260722.md`
- `protocols/PREREG_ALIGNPOSE_20260722.md`
- `protocols/PREREG_ALIGNPOSE_AMENDMENT_1_20260725.md`
- `protocols/PREREG_ALIGNPOSE_AMENDMENT_2_20260725.md`
- `protocols/PREREG_ALIGNPOSE_COLLAPSE_20260725.md`

The T-LESS, TYO-L and AlignPose protocols were not in the review-time supplement; they are
added for the final version byte for byte, and their SHA-256 values match those quoted during
review (supplement, Table "Claim-to-artifact map").

## Translation of the one non-English section

`protocols/SENSITIVITY_PROTOCOL_TLESS_SAM2_20260720.md` is reproduced byte-for-byte because
its SHA-256 is recorded in the paper's manifest chain; its closing self-review block is in
Chinese and is translated here:

- **Design self-review.** Decision rule: descriptive endpoints only, sentence templates
  pre-stated, no post-hoc claim shaping. CI: frozen scene-cluster bootstrap, new documented
  seed. Controls: same-session GT byte replication; post-score overlap audit;
  erosion/dilation variants. Confounds: non-object region selection and planar
  self-similarity named in advance and quantified by the audit rather than excluded.
  Ties: frozen tie tolerance inherited. Leakage: ground truth opened only after scoring;
  no tuning after the first score.
- **v1.1 addendum.** Pre-check thresholds (median IoU >= 0.25, 8/12 propagation) fixed
  before any pre-check output was seen; no tuning inside the pre-check; scenes fixed in
  advance to {1, 10, 20}; both branches report the full IoU distribution.
- **v1.1 addendum.** The three privilege tiers (annotation / calibration / sensor) and the
  rebuttal boundary were written in advance; the phrasing "all privileges removed" is
  prohibited.

## Notes

- Two comment lines that carried an author name were removed before packaging; no
  executable line was touched and no recorded artifact hash covers those files.
- Provenance: the paper's SAM2 manifest records SHA-256 for `itodd_deprivileged_core.py`,
  `run_itodd_deprivileged.py` and `run_tless_boundary.py`; the copies here match those
  recorded values byte for byte.
- Third-party sources audited in Sec 5.6 (OVE6D, MegaPose) are not redistributed here;
  the analysis scripts operate on their public releases at the commits named in the paper.
