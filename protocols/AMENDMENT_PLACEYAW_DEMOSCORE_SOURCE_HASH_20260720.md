# Amendment: Demo-SCORE canonical source hash

Date: 2026-07-20 +08:00, before collecting any new Demo-SCORE online rollout.

The original freeze recorded SHA-256
`A9831A13F0143B3D4CE784C00E5716C028F0C8BF1A254C17C82855D2C1B74CF9`
for `demo_score/demo_score/models.py`. That value hashes the Windows checkout with
Git-converted CRLF line endings. A clean Linux checkout of the same official commit
`b82a5ece97b8975643b14703734afa8f24ab7b0a` contains the canonical LF blob with
SHA-256 `37E3F724DF25C15D317CC33BA5CE7DFD2ECEA87AC9FBAA9952BB978674CD8687`.

The runner now checks the canonical Linux byte hash. The repository commit, tracked
source, `TransformerClassifier`, architecture, adapter, online budget, seeds, selection
budget, policy training, evaluation, and statistical decision rule are unchanged. The
amendment hash is included in every newly generated artifact.
