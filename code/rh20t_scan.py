"""R1 pass-1 (fast): scan every RH20T LeRobot port on HF for meta/rh20t_episodes.json (small, carries
`rating` + `task_id`), and count failures (rating<=1) for the first-moment-invariant tasks.

CRITICAL distinction, fixed before counting: most first-moment-invariant RH20T tasks rotate an object
about its own symmetry axis (lid, knob, dial, bulb) -- those are blind to the centroid AND to us (the
stabilizer limit our own Sec 4.3 states). Only tasks whose object breaks that symmetry are readable:
  31  cover the box        (rectangular lid yaw)
  48  rotate steering wheel CW    (spokes break the axis symmetry)
  49  rotate steering wheel CCW
  132 stack blocks into a cross   (relative yaw of two elongated blocks)
So the R1-eligible pool is GEOM = {31,48,49,132}; the rest are reported as a shared blind spot.
"""
import json, urllib.request
from collections import Counter, defaultdict

BASE = "https://hf-mirror.com"
ROT = {31: "cover-box", 48: "wheel-cw", 49: "wheel-ccw", 132: "cross-stack",
       42: "screw-lid", 59: "knob-up", 60: "knob-dn", 86: "dial", 120: "bulb",
       118: "tap-on", 119: "tap-off", 92: "clock-hands"}
GEOM = {31, 48, 49, 132}


def get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode())


def main():
    repos = [d["id"] for d in get(f"{BASE}/api/datasets?search=rh20t&limit=100")]
    print(f"candidate repos: {len(repos)}", flush=True)
    tot = defaultdict(Counter)
    per_repo = defaultdict(lambda: defaultdict(Counter))
    found = []
    for repo in repos:
        try:
            ep = get(f"{BASE}/datasets/{repo}/resolve/main/meta/rh20t_episodes.json")
            items = list(ep.values()) if isinstance(ep, dict) else ep
            if not items or "rating" not in items[0]:
                continue
            found.append((repo, len(items)))
            for e in items:
                t = e.get("task_id")
                if t in ROT and e.get("rating") is not None:
                    k = "fail" if int(e["rating"]) <= 1 else "succ"
                    tot[t][k] += 1
                    per_repo[repo][t][k] += 1
        except Exception:
            continue
    print(f"\nrepos WITH per-episode ratings: {found}\n", flush=True)
    print("=== first-moment-invariant tasks, pooled over those repos ===")
    for t in sorted(tot):
        tag = "  <== GEOMETRICALLY READABLE" if t in GEOM else "  (symmetry-blind to us too)"
        print(f"  task {t:>3} {ROT[t]:<12} {dict(tot[t])}{tag}")
    n_read = sum(tot[t]["fail"] for t in GEOM)
    print(f"\nR1-eligible (readable) failures available: {n_read}")
    print("per-repo breakdown for readable tasks:")
    for repo, d in per_repo.items():
        sub = {t: dict(c) for t, c in d.items() if t in GEOM and c["fail"]}
        if sub:
            print(f"  {repo}: {sub}")
    json.dump({"found": found, "totals": {str(k): dict(v) for k, v in tot.items()},
               "per_repo": {r: {str(t): dict(c) for t, c in d.items()} for r, d in per_repo.items()},
               "n_readable_failures": n_read},
              open("/root/autodl-tmp/rh20t_scan.json", "w"), indent=1)
    print("__SCAN_DONE__", flush=True)


if __name__ == "__main__":
    main()
