"""Pick the benchmark: 36 main tasks + 4 pilot tasks, stratified by repo and kind.
Deterministic (seeded); prefers larger ground-truth sets so contexts fill up."""
import json, random, sys
from collections import defaultdict
rows = [json.loads(l) for l in open(sys.argv[1])]
rng = random.Random(20261223)
by = defaultdict(lambda: defaultdict(list))
for r in rows: by[r["repo"]][r["kind"]].append(r)
main, pilot = [], []
per_repo = {"rich": 5, "mini-swe-agent": 5, "click": 5, "httpx": 5, "flask": 4, "requests": 4, "attrs": 4, "tqdm": 4}
for repo, k in per_repo.items():
    chosen = []
    for kind in ("subclass", "raises", "env", "decorated"):
        c = sorted(by[repo][kind], key=lambda r: -r["n_gt"])
        if c: chosen.append(c[0])
    calls = sorted(by[repo]["calls"], key=lambda r: -r["n_gt"])
    calls = [c for c in calls if c["n_gt"] >= 8] or calls
    rng.shuffle(calls)
    for c in calls:
        if len(chosen) >= k: break
        chosen.append(c)
    main += chosen[:k]
    spare = [c for c in calls if c not in chosen]
    if spare and len(pilot) < 4 and repo in ("mini-swe-agent", "click", "httpx", "rich"):
        pilot.append(spare[0])
for name, sel in (("tasks_main.jsonl", main), ("tasks_pilot.jsonl", pilot)):
    with open(name, "w") as f:
        for r in sel: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(sel), sum(r["n_gt"] for r in sel) / len(sel))
for r in main: print(r["id"], r["n_gt"])
