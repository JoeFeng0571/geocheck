# TYO-L External Replication Code Freeze

Frozen: 2026-07-20, before downloading or inspecting TYO-L archives or metadata.

```text
PREREG_TYOL_EXTERNAL_REPLICATION_20260720.md
FCC640BC40E98275C37C19B418DD896B66EE5F512DA429A43D0043B6DBCF06A9

code_release/run_tyol_replication.py
72B7A40BF66848082DBB9DD46202E8841E80E9EF8AC233951BA74ABBE5E1F610

code_release/analyze_tyol_replication.py
3A95C52E19A2B9F1118996C1D2090A1B832A30A254F1D642B9DBD507E20C38B4

code_release/test_tyol_replication.py
91E0BA9FE424DF394965FFBC970D98A1EDD29F9707E0C7B932B550B338209078
```

Pre-freeze verification:

```text
python -m pytest code_release -q
147 passed in 6.60s
python -m py_compile code_release/run_tyol_replication.py \
  code_release/analyze_tyol_replication.py code_release/test_tyol_replication.py
exit 0
```

Execution order is binding:

1. upload and re-check these hashes;
2. download official TYO-L archives and record final archive SHA-256 values;
3. run `--premise-only` and inspect only coverage/support/background qualification;
4. stop if fewer than 15 scenes qualify;
5. otherwise run the frozen target scorer once and then the frozen analyzer;
6. a deterministic replay may check byte identity but may not change the result.

No threshold, pair, candidate, score, normalization, cluster, or gate change is permitted
after this freeze. Any changed run is exploratory and cannot be called independent replication.
