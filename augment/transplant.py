"""Fixture-skill transplant: replay a fixture task's demo in ANOTHER scene that has the same fixture type.

  python -m augment.transplant plan --out DIR                       # list (source task, target scene) pairs + write their BDDL files
  python -m augment.transplant gen  --out DIR --demos 0-9 --n 3 --cap 10 --workers 20
  python -m augment.farm report --out DIR                           # same index.jsonl format as the farm

Pairs (counted from the 130 BDDL files, see docs/augmentations_needed_for_libero.md):
  A  goal touches one fixture and no movable object (open/close a drawer or microwave, stove on/off)
  B  goal touches one fixture and one movable object whose type already exists in the target scene (B2, inserting a missing
     object, is not built)
The new BDDL is the TARGET scene's file with the source task's :language, :goal and :obj_of_interest (instance names mapped by
type), the fixture's articulation :init (an open drawer stays open) and any fixture sub-region the goal needs.
The source demo is cut into chain phases (fixture phases already live in the fixture's frame) and rebuilt against the target
scene's freshly sampled + settled layout; only rollouts that satisfy the target BDDL goal count as success.
"""
import argparse, collections, glob, json, os, re, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARENA = {"table", "kitchen_table", "living_room_table", "study_table", "floor", "coffee_table"}
ART = ("Open", "Close", "Turnon", "Turnoff")


# ------------------------------------------------------------------ BDDL text helpers
def block(t, head):
    """(start, end) of the balanced block that starts with `head`, or None."""
    s = t.find(head)
    if s < 0: return None
    d = 0
    for i in range(s, len(t)):
        if t[i] == "(": d += 1
        elif t[i] == ")":
            d -= 1
            if d == 0: return s, i + 1
    return None


def decls(t, head):
    """{instance: type} from a (:fixtures ...) or (:objects ...) block."""
    b = block(t, head); out = {}
    if not b: return out
    for line in t[b[0]:b[1]].splitlines()[1:]:
        if "-" not in line: continue
        names, typ = line.split("-", 1)
        for n in names.split(): out[n] = typ.strip().rstrip(")").strip()
    return out


def parse(t):
    fx = {k: v for k, v in decls(t, "(:fixtures").items() if v not in ARENA}
    ob = decls(t, "(:objects")
    g = block(t, "(:goal"); goal = t[g[0]:g[1]]
    lang = re.search(r"\(:language\s*(.*?)\)", t, re.S).group(1).strip()
    args = re.findall(r"\(\w+\s+(\w+)(?:\s+(\w+))?\)", goal)
    args = [a for p in args for a in p if a]
    def owner(a):
        for n in sorted(list(fx) + list(ob), key=len, reverse=True):
            if a == n or a.startswith(n + "_"): return n
        return None
    used = {owner(a) for a in args} - {None}
    return dict(fx=fx, ob=ob, goal=goal, lang=lang, used_fx=sorted(used & set(fx)), used_ob=sorted(used & set(ob)), owner=owner)


def region_block(t, name, target):
    """Text of the region `name` whose :target is `target` inside (:regions ...), or None."""
    for m in re.finditer(rf"\(\s*{re.escape(name)}\s*\n?\s*\(:target\s+{re.escape(target)}\s*\)", t):
        b = block(t[m.start():], "(")
        return t[m.start():m.start() + b[1]]
    return None


def make_bddl(src, tgt, max_ob=2):
    """Target layout's BDDL carrying the source task (instance names mapped by type). Returns (text, name_map) or raises ValueError.
    Allowed sources: at most one fixture and at most two movable objects in the goal (single pick-place, fixture skill, or both)."""
    S, T = parse(src), parse(tgt)
    if len(S["used_fx"]) > 1 or len(S["used_ob"]) > max_ob or not (S["used_fx"] or S["used_ob"]): raise ValueError("not a single-object/fixture task")
    for n in S["used_ob"]:            # "the bowl between the plate and the ramekin": the phrase is only true in the source layout
        if sum(v == S["ob"][n] for v in S["ob"].values()) > 1: raise ValueError(f"relational source: {S['ob'][n]} has same-type peers")
    m = {}
    for n in S["used_fx"] + S["used_ob"]:
        typ = (S["fx"].get(n) or S["ob"].get(n)); pool = T["fx"] if n in S["fx"] else T["ob"]
        cand = sorted(k for k, v in pool.items() if v == typ)
        if not cand: raise ValueError(f"target has no {typ}")
        if len(cand) > 1 and n in S["ob"] and sum(v == typ for v in S["ob"].values()) == 1 and len(S["used_ob"]) > 0:
            raise ValueError(f"target has {len(cand)} x {typ}: ambiguous")
        if len(cand) > 1 and n in S["fx"]: raise ValueError(f"target has {len(cand)} x {typ}: ambiguous")
        m[n] = cand[0]
    ren = lambda s: re.sub(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, sorted(m, key=len, reverse=True))) + r")(?=[_\s)]|$)", lambda k: m[k.group(1)], s)
    goal_t = ren(S["goal"])
    for a in re.findall(r"\(\w+\s+(\w+)(?:\s+(\w+))?\)", goal_t):          # world regions (e.g. a stove-front area) must exist in the target
        for x in a:
            if x and S["owner"](x) is None and x not in m.values() and not any(x == v or x.startswith(v + "_") for v in m.values()) and x not in tgt:
                raise ValueError(f"target has no region {x}")
    out = tgt
    lb = block(out, "(:language"); out = out[:lb[0]] + f"(:language {S['lang']})" + out[lb[1]:]
    gb = block(out, "(:goal"); out = out[:gb[0]] + goal_t + out[gb[1]:]
    ob = block(src, "(:obj_of_interest"); tb = block(out, "(:obj_of_interest")
    if ob and tb: out = out[:tb[0]] + ren(src[ob[0]:ob[1]]) + out[tb[1]:]
    if S["used_fx"]:
        # fixture sub-regions the goal / init refer to (wooden_cabinet_1_bottom_region -> region bottom_region of the fixture)
        fx_s = S["used_fx"][0]; fx_t = m[fx_s]
        sb = block(src, "(:init"); init_src = src[sb[0]:sb[1]]
        art_src = [l for l in re.findall(r"\((?:%s)\s+\w+\)" % "|".join(ART), init_src) if re.search(rf"\s{re.escape(fx_s)}_", l)]
        need = set(re.findall(rf"\b{re.escape(fx_s)}_(\w+)", S["goal"] + " ".join(art_src)))
        for r in sorted(need):
            if region_block(out, r, fx_t): continue
            rs = region_block(src, r, fx_s)
            if rs is None: raise ValueError(f"source has no region {r} on {fx_s}")
            rb = block(out, "(:regions"); out = out[:rb[1] - 1] + "  " + rs.replace(fx_s, fx_t) + "\n  )" + out[rb[1]:]
        # articulation state of the fixture: drop the target's, take the source's (a "close the drawer" task starts open)
        ib = block(out, "(:init"); init_t = out[ib[0]:ib[1]]
        init_t = re.sub(r"\n?\s*\((?:%s)\s+%s_\w+\)" % ("|".join(ART), re.escape(fx_t)), "", init_t)
        if art_src: init_t = init_t[:-1].rstrip() + "\n    " + "\n    ".join(ren(l) for l in art_src) + "\n  )"
        out = out[:ib[0]] + init_t + out[ib[1]:]
    return out, m


ENVS = {"main_table": ("table", "Tabletop"), "kitchen_table": ("kitchen_table", "Kitchen_Tabletop"),
        "living_room_table": ("living_room_table", "Living_Room_Tabletop"), "study_table": ("study_table", "Study_Tabletop"),
        "floor": ("floor", "Floor")}


def current_env(t):
    return next((k for k, v in decls(t, "(:fixtures").items() if k in ENVS), None)


def make_env_bddl(t, new):
    """Same task on another surface (LIBERO-PRO's environment swap, generalised to all five surfaces)."""
    cur = current_env(t)
    if cur is None or cur == new: raise ValueError(f"surface {cur} -> {new}")
    out = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(cur)}(?=[_\s)]|$)", new, t)
    out = re.sub(r"\(define\s*\(problem\s+LIBERO_[A-Za-z_]*\)", f"(define (problem LIBERO_{ENVS[new][1]}_Manipulation)", out, count=1)
    out = re.sub(rf"(^\s*{re.escape(new)}\s*-\s*)\w+", rf"\g<1>{ENVS[new][0]}", out, count=1, flags=re.M)
    return out


def layout_sig(t):
    """Two task files with the same surface, fixtures, objects and :init describe the same layout."""
    ib = block(t, "(:init"); rb = block(t, "(:regions")
    return (current_env(t), tuple(sorted(decls(t, "(:fixtures").items())), tuple(sorted(decls(t, "(:objects").items())),
            re.sub(r"\s+", " ", t[ib[0]:ib[1]]), re.sub(r"\s+", " ", t[rb[0]:rb[1]]) if rb else "")


# ------------------------------------------------------------------ pairs
def scene_key(suite, name):
    mm = re.match(r"([A-Z_]+SCENE\d+)", name)
    return mm.group(1) if mm else suite


def load_tasks(bddl_root, data_dir):
    d = json.load(open(f"{HERE}/task_buckets.json"))["tasks"]; out = []
    for t in d:
        p = f"{bddl_root}/{t['suite']}/{t['name']}.bddl"
        if not os.path.exists(p): continue
        txt = open(p).read()
        out.append(dict(suite=t["suite"], tid=t["task_id"], name=t["name"], bddl=p, txt=txt, info=parse(txt),
                        scene=scene_key(t["suite"], t["name"]), h5=f"{data_dir}/{t['name']}_demo.hdf5"))
    return out


POSITIONAL = re.compile(r"\b(between|next to|in the middle|on the (left|right)|at the (front|back)|from table center)\b")


def env_sig(t):
    """An ENVIRONMENT = surface + multiset of fixture and object types (layout / :init ignored): 130 tasks -> 32 environments."""
    return (current_env(t), tuple(sorted(decls(t, "(:fixtures").values())), tuple(sorted(decls(t, "(:objects").values())))


def named_heads(info):
    """Head nouns of the source's entities that the instruction names ('cabinet', 'bowl', 'stove'): each must exist exactly once in the
    target as well, or the transplanted instruction would refer to something missing / ambiguous."""
    words = set(re.findall(r"[a-z]+", info["lang"].lower())); out = set()
    for typ in list(info["fx"].values()) + list(info["ob"].values()):
        h = typ.split("_")[-1]
        if h in words: out.add(h)
    return out


def b4_skip(s):
    if s["suite"] == "libero_spatial": return "libero_spatial source (positional which-object instructions)"
    if POSITIONAL.search(s["info"]["lang"].lower()): return "positional instruction"
    I = s["info"]
    if len(I["used_fx"]) > 1: return "more than one fixture in the goal"
    if len(I["used_fx"]) + len(I["used_ob"]) > 3: return "more than three entities"
    return None


def plan(a):
    """Kinds: A fixture skill, B fixture + object, R object-only pick-place (re-targeted into other layouts), E same task on another
    surface. A/B/R targets are the distinct layouts of all 130 tasks (other than the source's own)."""
    tasks = load_tasks(a.bddl_root, a.data); kinds = set(a.kinds.split(","))
    layouts = collections.OrderedDict()
    for t in tasks: layouts.setdefault(layout_sig(t["txt"]), t)
    os.makedirs(f"{a.out}/bddl", exist_ok=True); pairs = []; fails = collections.Counter()
    def add(s, kind, tag, txt, tg, m):
        fn = f"{a.out}/bddl/{s['suite']}_{s['tid']}__{tag}.bddl"; open(fn, "w").write(txt)
        pairs.append(dict(uid=f"{s['suite']}#{s['tid']}@{tag}", kind=kind, src_suite=s["suite"], src_tid=s["tid"], src_h5=s["h5"],
                          tgt_scene=tag, tgt_suite=tg["suite"], tgt_tid=tg["tid"], bddl=fn, map=m, language=s["info"]["lang"]))
    if getattr(a, "b4", False):
        envs = collections.OrderedDict()
        for t in tasks: envs.setdefault(env_sig(t["txt"]), t)
        layouts = envs
    for s in tasks:
        I = s["info"]; sig = env_sig(s["txt"]) if getattr(a, "b4", False) else layout_sig(s["txt"])
        if "E" in kinds:
            for env in ENVS:
                if env == current_env(s["txt"]): continue
                try: add(s, "E", env, make_env_bddl(s["txt"], env), s, {})
                except ValueError as e: fails[f"E: {e}"] += 1
        b4 = getattr(a, "b4", False); max_ob = 3 if b4 else 2
        if len(I["used_fx"]) > 1 or len(I["used_ob"]) > max_ob or not (I["used_fx"] or I["used_ob"]): continue
        kind = "A" if not I["used_ob"] else "B" if I["used_fx"] else "R"
        if kind not in kinds: continue
        if b4:
            why = b4_skip(s)
            if why: fails[f"{kind}: {why}"] += 1; continue
        for k, (lsig, tg) in enumerate(layouts.items()):
            if b4:
                if lsig == sig: continue                                       # own environment: that is the original task
            elif lsig == sig or tg["scene"] == s["scene"] and kind != "R": continue
            if lsig[0] != sig[0] and kind == "R" and not a.cross_surface: continue
            if b4:
                th = {}
                for typ in list(tg["info"]["fx"].values()) + list(tg["info"]["ob"].values()): th[typ.split("_")[-1]] = th.get(typ.split("_")[-1], 0) + 1
                bad = [h for h in named_heads(I) if th.get(h, 0) != 1]
                if bad: fails[f"{kind}: instruction noun missing/ambiguous in target"] += 1; continue
            try: txt, m = make_bddl(s["txt"], tg["txt"], max_ob)
            except ValueError as e: fails[f"{kind}: {str(e).split(':')[0]}"] += 1; continue
            add(s, kind, f"{tg['suite']}_{tg['tid']}", txt, tg, m)
    json.dump(pairs, open(f"{a.out}/pairs.json", "w"), indent=1)
    c = collections.Counter(p["kind"] for p in pairs)
    print(f"{len(pairs)} pairs ({dict(c)}); not built: {dict(fails)}")
    return pairs


# ------------------------------------------------------------------ generation
def run_pair(spec):
    """Never lets one pair kill the pool: LIBERO's placement sampler drops into pdb when a generated scene cannot be laid out
    (-> bdb.BdbQuit without a terminal); such pairs are recorded in the log as errors."""
    try: return _run_pair(spec)
    except BaseException as e:
        msg = f"{type(e).__name__}: {str(e)[:120]}"
        with open(f"{spec['out']}/pair_errors.jsonl", "a") as f: f.write(json.dumps(dict(uid=spec["pair"]["uid"], why=msg)) + "\n")
        return dict(uid=spec["pair"]["uid"], error=1, why=msg)


def _run_pair(spec):
    from .env_adapter import LiberoAdapter
    from . import scene as SC, generate as G, chain as C, paths as PA, run as R, farm as F
    import h5py
    p, demos, n_target, cap, rnd, out = (spec[k] for k in ("pair", "demos", "n", "cap", "round", "out"))
    typ = "transplant"; tdir = f"{out}/{p['src_suite']}_{p['src_tid']}__{p['tgt_scene']}"; os.makedirs(tdir, exist_ok=True)
    todo = [d for d in demos if not os.path.exists(f"{tdir}/demo_{d}__{typ}__r{rnd}.json")]
    if not todo: return dict(uid=p["uid"], skipped_done=len(demos))
    G.SETTLE.update(pos=0.004, rot=0.03, max=25)
    sad = LiberoAdapter(p["src_suite"], p["src_tid"], offscreen=False)
    tad = LiberoAdapter(p["tgt_suite"], p["tgt_tid"], offscreen=False, bddl=p["bddl"])
    h5 = h5py.File(p["src_h5"], "r"); res = collections.Counter(); mp = p["map"]
    index = spec.get("index", "index.jsonl"); lay = spec.get("layout"); cfg = SC.Cfg(**spec.get("cfg", {}))
    new_pose = lambda n: tad.obj_pose(mp.get(n, n))
    for dn in todo:
        t0 = time.time(); name = f"demo_{dn}"; line = dict(task=p["uid"], demo=name, type=typ, round=rnd)
        try:
            d = h5[f"data/{name}"]; acts = d["actions"][()]
            if "model_file" in d.attrs:
                try: sad.load_demo_model(d.attrs["model_file"])
                except Exception: pass
            tr = C.trace(sad, d["states"][0], acts)
            phases = C.derive_phases(sad, tr, acts) if tr["success"] else None
            if not tr["success"]: line.update(status="skipped", reason="source replay failed", n_success=0, n_sim=0)
            elif not phases: line.update(status="skipped", reason="no phases found", n_success=0, n_sim=0)
            else:
                rng = np.random.default_rng(F.seed_for(p["uid"], name, typ, rnd))
                arrs, metas, rej = {}, [], collections.Counter(); ns = nsim = tries = 0
                while ns < n_target and nsim < cap and tries < cap * 4:
                    tries += 1
                    tad.env.seed(int(rng.integers(2**31))); tad.env.reset(); tad._bind()          # fresh target layout from its BDDL regions
                    ana = SC.analyze(tad, tad.flat_state()); flat = ana.flat0; scene = {}
                    if lay:                                          # b4: re-layout the target scene on top of LIBERO's own sampling
                        ops = R.pick_ops(lay, tad, ana, rng, SC.available_ops(tad, ana))
                        if ops:
                            try: res_ = SC.plan(tad, ana, rng, ops, cfg); flat = res_["flat"]; scene = res_["record"]
                            except SC.Reject as r: rej[r.code] += 1; continue
                    tad.set_state(flat)
                    steps, tags = C.build_chain(tr, acts, phases, new_pose, tad.eef_pose())
                    ok_r, why = PA.reach_ok(tad, [T for T, _ in steps])
                    if not ok_r: rej["reach"] += 1; continue
                    o = G.execute(tad, flat, steps, tags, record_obs=False)
                    ok = bool(o["success"]); outcome, why = R.classify(o, tad, ok, chain=True)
                    k = nsim; nsim += 1; ns += ok
                    arrs[f"s{k}"] = np.array(o["states"]); arrs[f"a{k}"] = np.array(o["actions"], np.float32)
                    rle = []; [rle.append([t, 1]) if not rle or rle[-1][0] != t else rle[-1].__setitem__(1, rle[-1][1] + 1) for t in o["tags"]]
                    metas.append(dict(k=k, success=ok, outcome=outcome, why=why, n_steps=len(o["actions"]), ops=["transplant"] + scene.get("ops", []),
                                      scene=dict(scene, ops=["transplant"] + scene.get("ops", []), src=f"{p['src_suite']}#{p['src_tid']}", tgt_scene=p["tgt_scene"], map=mp, kind=p["kind"]),
                                      fixture_poses=tad.fixture_poses(), tags_rle=rle))
                tmp = f"{tdir}/.tmp_{os.getpid()}"
                np.savez_compressed(tmp + ".npz", **arrs); os.replace(tmp + ".npz", f"{tdir}/demo_{dn}__{typ}__r{rnd}.npz")
                oc = collections.Counter(m_["outcome"] for m_ in metas)
                line.update(status="ok", n_success=ns, n_sim=nsim, rejects=dict(rej), outcomes=dict(oc), bddl=os.path.basename(p["bddl"]),
                            language=p["language"])
                with open(tmp + ".json", "w") as f: json.dump(dict(index=line, attempts=metas), f, default=float)
                os.replace(tmp + ".json", f"{tdir}/demo_{dn}__{typ}__r{rnd}.json")
        except Exception as e:
            line.update(status="error", reason=f"{type(e).__name__}: {str(e)[:150]}", n_success=0, n_sim=0)
        line["secs"] = round(time.time() - t0, 1)
        if line["status"] != "ok":
            with open(f"{tdir}/demo_{dn}__{typ}__r{rnd}.json", "w") as f: json.dump(dict(index=line, attempts=[]), f)
        with open(f"{tdir}/{index}", "a") as f: f.write(json.dumps(line) + "\n")
        res[line["status"]] += 1; res["success"] += line.get("n_success", 0); res["sim"] += line.get("n_sim", 0)
    sad.close(); tad.close()
    return dict(uid=p["uid"], **res)


def gen(a):
    import multiprocessing as mp
    from .farm import parse_demos
    pairs = json.load(open(f"{a.out}/pairs.json"))
    if a.pairs != "all": pairs = [p for p in pairs if p["uid"] in a.pairs.split(",") or p["kind"] in a.pairs.split(",")]
    demos = parse_demos(a.demos)
    specs = [dict(pair=p, demos=demos[i:i + a.chunk], n=a.n, cap=a.cap, round=a.round, out=a.out)
             for p in pairs for i in range(0, len(demos), a.chunk)]
    print(f"{len(pairs)} pairs x {len(demos)} demos -> {len(specs)} batches on {a.workers} workers", flush=True)
    t0 = time.time(); tot = collections.Counter()
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=4) as pool:
        for i, r in enumerate(pool.imap_unordered(run_pair, specs, chunksize=1)):
            for k in ("success", "sim", "ok", "skipped", "error"): tot[k] += r.get(k, 0)
            print(f"[{i+1}/{len(specs)}] {r.get('uid')}: success {r.get('success', 0)}/{r.get('sim', 0)} | total {tot['success']}/{tot['sim']} "
                  f"err {tot['error']} {time.time()-t0:.0f}s", flush=True)
    print("DONE", dict(tot), f"{time.time()-t0:.0f}s")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["plan", "gen"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--bddl-root", default=os.path.expanduser("~/rvla_ws/third_party/LIBERO/libero/libero/bddl_files"))
    ap.add_argument("--data", default=os.path.expanduser("./data/libero_demos_all"))
    ap.add_argument("--pairs", default="all", help="all | A | B | R | E | comma list of pair uids")
    ap.add_argument("--kinds", default="A,B,R,E", help="plan: which kinds of pairs to build")
    ap.add_argument("--cross-surface", action="store_true", help="plan: let R pairs use layouts on another surface")
    ap.add_argument("--b4", action="store_true", help="plan: b4 rules (targets = environments, no libero_spatial / positional sources, <= 3 entities)")
    ap.add_argument("--demos", default="0-9"); ap.add_argument("--n", type=int, default=3); ap.add_argument("--cap", type=int, default=10)
    ap.add_argument("--round", type=int, default=0); ap.add_argument("--chunk", type=int, default=5); ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    plan(a) if a.cmd == "plan" else gen(a)


if __name__ == "__main__":
    main()
