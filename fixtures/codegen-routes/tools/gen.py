import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(ROOT, "schema", "routes.json")) as f:
    routes = json.load(f)

lines = ["import handlers", "", "ROUTES = {"]
for r in routes:
    lines.append(f"    ({r['method']!r}, {r['path']!r}): (handlers.{r['handler']}, {r['role']!r}),")
lines.append("}")
with open(os.path.join(ROOT, "generated", "routes.py"), "w") as f:
    f.write("\n".join(lines) + "\n")
