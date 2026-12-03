# T-LESS External Confirmation Code Freeze

Frozen: 2026-07-20, after archive-format inspection and before any target candidate score.

| Artifact | SHA-256 |
|---|---|
| `PREREG_TLESS_EXTERNAL_BOUNDARY_20260720.md` | `E9572512EAD7C1CB3604FAFB307E813EAFC2D854EC8F8DCCF4A20F392D2F80A4` |
| `PREREG_TLESS_AMENDMENT_1_20260720.md` | `345737D897F82F0A4F53D3285CF02CC391B041529CE9138C851712A4D03141D7` |
| `code_release/run_tless_boundary.py` | `0D707E2A9F9049D87D6F8F7E23685BBCD787AE8B63CD26C37D44DEC34DA606AB` |
| `code_release/analyze_tless_boundary.py` | `4A83A2137AF1611C8E18C011191049199FACE57573A34CDC337A75E151C845F1` |
| `code_release/test_tless_boundary.py` | `0EE7B61C74D07AE109B3A2CDA3CF06130FF52FE13235ED30F94BB1FF46AFB91F` |

Official archive hashes were independently verified on AutoDL before extraction and match the
preregistration. Pre-freeze verification: `python -m pytest code_release -q` returned `142 passed`.

The only opened T-LESS content before this freeze was score-blind BOP format metadata needed to
confirm paths, image counts, depth scale, and the presence of official camera poses. No target point
cloud, background residual, candidate score, pairwise correctness, or aggregate was generated.
