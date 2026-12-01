"""Which of the recorded candidate patches could the live patcher express? Static: old vs new top-level AST per file."""
import ast, glob, os, re, shutil, subprocess, sys, tempfile, json
BASE = sys.argv[1]; PATCHES = sys.argv[2]
INITISH = re.compile(r"^(__init__|__post_init__|init_.*|_init_.*|alloc_.*|_alloc.*|_maybe_build.*|_build.*|build_.*|setup.*|_setup.*|load_weights|create.*|_create.*|_ensure_.*buffers.*|register.*)$")

def key(node, counts):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)): return ("def", node.name)
    if isinstance(node, ast.ClassDef): return ("class", node.name)
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        ts = node.targets if isinstance(node, ast.Assign) else [node.target]
        names = tuple(t.id for t in ts if isinstance(t, ast.Name))
        if names and len(names) == len(ts): return ("assign", names)
    d = ast.dump(node); counts[d] = counts.get(d, 0) + 1
    return ("other", d, counts[d])

def index(tree):
    c = {}; return {key(n, c): n for n in tree.body}

def classify(old, new):
    out = {"moved": [], "added": [], "assign": [], "kernel": [], "unsupported": [], "initish": []}
    ot, nt = index(ast.parse(old)), index(ast.parse(new))
    for k, n in nt.items():
        if k in ot and ast.dump(ot[k]) == ast.dump(n): continue
        if k[0] == "other":
            (out["added"] if isinstance(n, (ast.Import, ast.ImportFrom)) else out["unsupported"]).append("module-level: " + ast.unparse(n)[:70].replace("\n", " "))
        elif k[0] == "assign":
            out["assign"].append(",".join(k[1]))
        elif k[0] == "def":
            deco = [ast.unparse(d) for d in n.decorator_list]
            if any("triton.jit" in d for d in deco): out["kernel"].append(k[1])
            elif k not in ot: out["added"].append(k[1])
            else:
                out["moved"].append(k[1])
                if INITISH.match(k[1]): out["initish"].append(k[1])
        else:
            if k not in ot: out["added"].append("class " + k[1]); continue
            o = ot[k]
            head = lambda c: ([ast.dump(d) for d in c.decorator_list], [ast.dump(b) for b in c.bases], [ast.dump(x) for x in c.keywords])
            if head(o) != head(n): out["unsupported"].append(f"class {k[1]}: bases or decorators changed")
            om = {}; cc = {}
            for b in o.body: om[key(b, cc)] = b
            cc = {}
            for b in n.body:
                bk = key(b, cc)
                if bk in om and ast.dump(om[bk]) == ast.dump(b): continue
                if bk[0] == "def":
                    name = f"{k[1]}.{bk[1]}"
                    (out["moved"] if bk in om else out["added"]).append(name)
                    if bk in om and INITISH.match(bk[1]): out["initish"].append(name)
                elif bk[0] == "assign":
                    (out["added"] if bk not in om else out["assign"]).append(f"{k[1]}.{','.join(bk[1])}")
                elif isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant): pass
                else: out["unsupported"].append(f"class {k[1]} body: {ast.unparse(b)[:60]!r}")
    return out

rows = []
for p in sorted(glob.glob(os.path.join(PATCHES, "*.patch"))):
    work = tempfile.mkdtemp()
    text = open(p).read()
    files = re.findall(r"^diff --git a/(\S+)", text, re.M)
    row = {"patch": os.path.basename(p), "files": len(files), "nonpy": [], "newfiles": [], "unsupported": [], "initish": [], "kernels": 0, "moved": 0, "added": 0, "assign": []}
    # the patch applies on top of its recorded base patches: build that base first
    base_dir = tempfile.mkdtemp()
    bases = json.load(open(p[:-6] + ".json")).get("base") or []
    allfiles = set(files)
    for b in bases:
        allfiles |= set(re.findall(r"^diff --git a/(\S+)", open(os.path.join(PATCHES, b + ".patch")).read(), re.M))
    for f in allfiles:
        src = os.path.join(BASE, f)
        for root in (base_dir, work):
            dst = os.path.join(root, f); os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(src): shutil.copy(src, dst)
    for b in bases:
        for root in (base_dir, work):
            subprocess.run(["patch", "-p1", "-s", "-d", root, "-i", os.path.join(PATCHES, b + ".patch")], capture_output=True, text=True)
    r = subprocess.run(["patch", "-p1", "-s", "-d", work, "-i", p], capture_output=True, text=True)
    row["base"] = bases
    if r.returncode: row["error"] = (r.stderr or r.stdout)[:200]; rows.append(row); continue
    for f in files:
        src = os.path.join(base_dir, f); dst = os.path.join(work, f)
        if not f.endswith(".py"): row["nonpy"].append(os.path.basename(f)); continue
        if not os.path.exists(src): row["newfiles"].append(os.path.basename(f)); continue
        c = classify(open(src).read(), open(dst).read())
        row["unsupported"] += [f"{os.path.basename(f)}: {u}" for u in c["unsupported"]]
        row["initish"] += c["initish"]; row["kernels"] += len(c["kernel"]); row["moved"] += len(c["moved"]); row["added"] += len(c["added"])
        row["assign"] += [f"{os.path.basename(f)}:{a}" for a in c["assign"]]
    rows.append(row); shutil.rmtree(work)
for r in rows:
    verdict = "NO " if (r["unsupported"] or r["nonpy"] or r.get("error")) else ("?  " if r["initish"] else "yes")
    print(f"{verdict} {r['patch']:28s} files={r['files']} funcs moved={r['moved']} added={r['added']} kernels={r['kernels']} new files={r['newfiles']} non-py={r['nonpy']}")
    for u in r["unsupported"][:4]: print("        unsupported:", u)
    if r["initish"]: print("        runs at construction (by name):", r["initish"][:6])
    if r["assign"]: print("        module/class values changed:", r["assign"][:6])
    if r.get("error"): print("        ERROR", r["error"])
