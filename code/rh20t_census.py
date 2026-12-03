"""R1 pass-1: metadata census of RH20T color archives (tonyfanggalaxies/RH20T, RH20T_color/cfgX tar.gz).
Streams each tar.gz over HTTP (no disk for bodies), extracts ONLY */metadata.json members, records
(folder, task_id, rating) for every episode. Purpose: exact per-config failure counts for the
first-moment-invariant tasks BEFORE deciding what to download for the R1 detection experiment.
Output: /root/autodl-tmp/rh20t_census.json (+ per-cfg progress lines).
"""
import io, json, re, tarfile, urllib.request

BASE = "https://hf-mirror.com"
REPO = "tonyfanggalaxies/RH20T"
CFGS = [int(x) for x in __import__("os").environ.get("CENSUS_CFGS", "1,2,4,5,6").split(",")]
OUT = "/root/autodl-tmp/rh20t_census.json"
ROT_TASKS = {31, 48, 49, 132, 42, 59, 60, 86, 118, 119, 120, 92, 65, 66, 69, 76, 77, 111}


def stream(url):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    return urllib.request.urlopen(req, timeout=120)


def census_cfg(cfg, results):
    url = f"{BASE}/datasets/{REPO}/resolve/main/RH20T_color/RH20T_cfg{cfg}.tar.gz"
    n_meta = 0
    with stream(url) as resp:
        tf = tarfile.open(fileobj=resp, mode="r|gz")
        for m in tf:
            if not m.name.endswith("metadata.json"):
                continue
            try:
                d = json.loads(tf.extractfile(m).read().decode("utf-8", "replace"))
            except Exception:
                continue
            folder = m.name.split("/")[-2] if "/" in m.name else m.name
            mt = re.match(r"task_(\d+)_user_(\d+)_scene_(\d+)_cfg_(\d+)", folder)
            if not mt:
                continue
            task = int(mt.group(1))
            rating = d.get("rating", d.get("score"))
            results.append(dict(cfg=cfg, folder=folder, task=task, rating=rating))
            n_meta += 1
            if n_meta % 200 == 0:
                print(f"  cfg{cfg}: {n_meta} metadata read", flush=True)
    print(f"cfg{cfg} DONE: {n_meta} episodes", flush=True)


def main():
    results = []
    for cfg in CFGS:
        print(f"== streaming cfg{cfg}", flush=True)
        try:
            census_cfg(cfg, results)
        except Exception as e:
            print(f"cfg{cfg} ERR {type(e).__name__}: {str(e)[:100]}", flush=True)
        json.dump(results, open(OUT, "w"))       # checkpoint after each cfg
    # summary for the rotation tasks
    from collections import Counter, defaultdict
    cell = defaultdict(Counter)
    for r in results:
        if r["task"] in ROT_TASKS and r["rating"] is not None:
            cell[(r["task"], r["cfg"])]["fail" if int(r["rating"]) <= 1 else "succ"] += 1
    print("\n=== ROTATION-TASK CENSUS (this run's cfgs) ===")
    for k in sorted(cell):
        print(f"  task {k[0]:>3} cfg{k[1]}: {dict(cell[k])}")
    tot = Counter()
    for k, c in cell.items():
        tot[k[0]] += c["fail"]
    print("  total failures by task:", dict(sorted(tot.items())))
    print("__CENSUS_DONE__", flush=True)


if __name__ == "__main__":
    main()
