"""Generate read-only investigation tasks with exact ground truth from Python ASTs.

Usage: python3 -I gen_tasks.py <repos_dir> <out.jsonl>
Every task asks for a set of items; ground truth is computed here, so scoring
needs no model judge. Item formats:
  path::Qualname  (path relative to the repo root, qualname like Class.method)
  NAME            (environment variable names)
"""
import ast, json, os, subprocess, sys
from collections import defaultdict

SCOPES = {
    "mini-swe-agent": ["src/minisweagent"],
    "requests": ["src/requests"],
    "click": ["src/click"],
    "flask": ["src/flask"],
    "httpx": ["httpx"],
    "rich": ["rich"],
    "attrs": ["src/attr", "src/attrs"],
    "tqdm": ["tqdm"],
}
EXCLUDE = ("rich/_unicode_data",)
URLS = {"mini-swe-agent": "SWE-agent/mini-swe-agent", "requests": "psf/requests",
        "click": "pallets/click", "flask": "pallets/flask", "httpx": "encode/httpx",
        "rich": "Textualize/rich", "attrs": "python-attrs/attrs", "tqdm": "tqdm/tqdm"}
MIN_GT, MAX_GT = 6, 40


def py_files(root, scopes):
    out = []
    for s in scopes:
        for dp, _, fs in os.walk(os.path.join(root, s)):
            rel_dp = os.path.relpath(dp, root)
            if rel_dp.startswith(EXCLUDE):
                continue
            out += [os.path.join(rel_dp, f) for f in fs if f.endswith(".py")]
    return sorted(out)


class Walker(ast.NodeVisitor):
    """Collect per-function facts with qualified names."""
    def __init__(self, path):
        self.path, self.stack = path, []
        self.classes = {}            # qualname -> [base names]
        self.raises = defaultdict(set)    # exc name -> {qualname}
        self.calls = defaultdict(set)     # callee simple name -> {qualname}
        self.decorated = defaultdict(set) # decorator name -> {qualname}
        self.env = set()

    def q(self, name):
        return ".".join(self.stack + [name])

    def visit_ClassDef(self, node):
        bases = []
        for b in node.bases:
            if isinstance(b, ast.Name): bases.append(b.id)
            elif isinstance(b, ast.Attribute): bases.append(b.attr)
            elif isinstance(b, ast.Subscript):
                v = b.value
                bases.append(v.id if isinstance(v, ast.Name) else getattr(v, "attr", ""))
        self.classes[self.q(node.name)] = bases
        self.stack.append(node.name); self.generic_visit(node); self.stack.pop()

    def _func(self, node):
        qn = self.q(node.name)
        for d in node.decorator_list:
            t = d.func if isinstance(d, ast.Call) else d
            name = t.id if isinstance(t, ast.Name) else getattr(t, "attr", None)
            if name: self.decorated[name].add(qn)
        self.stack.append(node.name)
        nested = []
        todo = list(node.body)
        while todo:                       # walk the body but stop at nested defs/classes
            sub = todo.pop()
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                nested.append(sub); continue
            if isinstance(sub, ast.Raise) and sub.exc is not None:
                e = sub.exc.func if isinstance(sub.exc, ast.Call) else sub.exc
                n = e.id if isinstance(e, ast.Name) else getattr(e, "attr", None)
                if n: self.raises[n].add(qn)
            if isinstance(sub, ast.Call):
                f = sub.func
                n = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
                if n: self.calls[n].add(qn)
            todo.extend(ast.iter_child_nodes(sub))
        for child in nested:
            self.visit(child)
        self.stack.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _func

    def visit_Call(self, node):
        self.generic_visit(node)

    def env_scan(self, tree):
        for n in ast.walk(tree):
            # os.environ["X"], os.environ.get("X"), os.getenv("X"), environ.get
            if isinstance(n, ast.Subscript) and _is_environ(n.value):
                k = _lit(n.slice)
                if k: self.env.add(k)
            if isinstance(n, ast.Call):
                f = n.func
                if isinstance(f, ast.Attribute) and f.attr in ("get", "pop", "setdefault") and _is_environ(f.value) and n.args:
                    k = _lit(n.args[0]);  k and self.env.add(k)
                if (isinstance(f, ast.Attribute) and f.attr == "getenv") or (isinstance(f, ast.Name) and f.id == "getenv"):
                    if n.args:
                        k = _lit(n.args[0]);  k and self.env.add(k)


def _is_environ(v):
    return (isinstance(v, ast.Attribute) and v.attr == "environ") or (isinstance(v, ast.Name) and v.id == "environ")


def _lit(v):
    return v.value if isinstance(v, ast.Constant) and isinstance(v.value, str) else None


def analyse(root, scope):
    facts = {"classes": {}, "raises": defaultdict(set), "calls": defaultdict(set),
             "decorated": defaultdict(set), "env": defaultdict(set)}
    for rel in py_files(root, scope):
        try:
            tree = ast.parse(open(os.path.join(root, rel), encoding="utf-8").read())
        except (SyntaxError, UnicodeDecodeError):
            continue
        w = Walker(rel)
        w.visit(tree); w.env_scan(tree)
        for qn, bases in w.classes.items():
            facts["classes"][f"{rel}::{qn}"] = bases
        for k in ("raises", "calls", "decorated"):
            for name, qns in getattr(w, k).items():
                facts[k][name] |= {f"{rel}::{qn}" for qn in qns}
        for e in w.env:
            facts["env"][e].add(rel)
    return facts


def subclasses(classes, base):
    """Transitive in-repo subclasses of `base` (matched by simple class name)."""
    by_simple = defaultdict(set)
    for item in classes:
        by_simple[item.split("::")[1].split(".")[-1]].add(item)
    found, frontier = set(), {base}
    while frontier:
        nxt = set()
        for item, bases in classes.items():
            if item not in found and any(b in frontier for b in bases):
                found.add(item); nxt.add(item.split("::")[1].split(".")[-1])
        frontier = nxt - {base}
    return found


def tasks_for(repo, root):
    scope = SCOPES[repo]
    f = analyse(root, scope)
    where = " and ".join(f"`{s}/`" for s in scope)
    fmt_q = ("End your answer with one line holding a JSON array of strings, each formatted as "
             "\"path/relative/to/repo/root.py::QualifiedName\" (e.g. \"pkg/mod.py::Class.method\").")
    out = []
    base_counts = defaultdict(int)
    for bases in f["classes"].values():
        for b in bases: base_counts[b] += 1
    for base in sorted(base_counts):
        gt = subclasses(f["classes"], base)
        if MIN_GT <= len(gt) <= MAX_GT and base not in ("object", "Protocol", "Generic", "NamedTuple", "TypedDict", "Enum", "IntEnum", "str", "dict"):
            out.append(("subclass", base, f"List every class defined under {where} that inherits from `{base}`, directly or through other classes defined there. {fmt_q}", gt))
    for exc, gt in sorted(f["raises"].items()):
        if MIN_GT <= len(gt) <= MAX_GT and exc != "NotImplementedError":
            out.append(("raises", exc, f"List every function or method defined under {where} whose own body contains a `raise {exc}` statement (count nested functions separately; ignore mere re-raises of other exceptions). {fmt_q}", gt))
    for callee, gt in sorted(f["calls"].items()):
        if MIN_GT <= len(gt) <= MAX_GT and len(callee) >= 6 and not callee.startswith("__") and (callee[0].islower() or callee in ("Template","Cookies","Headers")) and callee not in ("isinstance", "getattr", "setattr", "hasattr", "super", "format", "append", "update", "startswith", "endswith", "replace", "encode", "decode"):
            out.append(("calls", callee, f"List every function or method defined under {where} that calls something named `{callee}` (as `{callee}(...)` or `obj.{callee}(...)`). {fmt_q}", gt))
    for dec, gt in sorted(f["decorated"].items()):
        if MIN_GT <= len(gt) <= MAX_GT and dec not in ("property", "staticmethod", "classmethod", "overload"):
            out.append(("decorated", dec, f"List every function or method defined under {where} decorated with `@{dec}` (with or without arguments). {fmt_q}", gt))
    env = set(f["env"])
    if MIN_GT <= len(env) <= MAX_GT:
        out.append(("env", "*", f"List the names of all environment variables read anywhere under {where} via `os.environ[...]`, `os.environ.get(...)` or `os.getenv(...)` with a literal name. End your answer with one line holding a JSON array of the variable names.", env))
    return out


if __name__ == "__main__":
    repos_dir, out_path = sys.argv[1], sys.argv[2]
    rows = []
    for repo in SCOPES:
        root = os.path.join(repos_dir, repo)
        commit = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
        for kind, key, q, gt in tasks_for(repo, root):
            rows.append({"id": f"{repo}:{kind}:{key}", "repo": repo, "url": f"https://github.com/{URLS[repo]}",
                         "commit": commit, "kind": kind, "key": key, "question": q,
                         "gt": sorted(gt), "n_gt": len(gt)})
    with open(out_path, "w") as fh:
        for r in rows: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(rows), Counter((r["repo"], r["kind"]) for r in rows))
