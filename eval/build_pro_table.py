#!/usr/bin/env python3
"""Builds the task list for the full LIBERO-PRO table (libero env, LIBERO-PRO package on PYTHONPATH).
Columns, one perturbation at a time (LIBERO-PRO README: "only one perturbation type can be active at a time"):
  std   standard LIBERO bddl + official init states                                   (LIBERO-PRO/libero/libero/{bddl,init}_files/<suite>)
  obj   libero_<suite>_object, released bddl + init files                             (object appearance)
  pos   libero_<suite>_swap                                                           (position)
  sem   libero_<suite>_lan                                                            (instruction)
  task  libero_<suite>_task                                                           (new task in the same scene, judged on its own goal)
  env   no released files: made here with LIBERO-PRO's own perturbation.py (use_environment only, ood_environment.yaml), then 50 init states
        per task with LIBERO-PRO's notebooks/generate_init_states.py logic (env built from the bddl, get_sim_state), exactly as perturbation.create_env does.
Max steps per suite as in the official run_libero_eval: goal 300, spatial 220, libero_10 520, object 280.
Writes OUT/tasks.json (one row per column x suite x task: column, suite, name, bddl, init, language, max_steps) and OUT/env/{bddl,init}/libero_<suite>_env/.
usage: build_pro_table.py --out outputs/libero_pro_table [--procs 20]"""
import argparse, json, os, re, sys, zipfile, pickle
from pathlib import Path
from multiprocessing import Pool
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=20); ap.add_argument("--pro", default=os.path.expanduser("~/rvla_ws/third_party/LIBERO-PRO")); a = ap.parse_args()
PRO = Path(a.pro); LL = PRO / "libero/libero"; OUT = Path(a.out).resolve(); sys.path.insert(0, str(PRO))
SUITES = ["libero_goal", "libero_spatial", "libero_10", "libero_object"]; MAXSTEPS = {"libero_goal": 300, "libero_spatial": 220, "libero_10": 520, "libero_object": 280}
COLS = {"std": "", "obj": "_object", "pos": "_swap", "sem": "_lan", "task": "_task", "env": "_env"}
lang = lambda f: re.search(r"\(:language\s+(.*?)\)", open(f).read(), re.S).group(1).strip()


def gen_inits(job):                                   # = LIBERO-PRO notebooks/generate_init_states.py for one bddl (50 states, fresh env each)
    bddl, out = job
    if Path(out).exists(): return out, "exists"
    import numpy as np
    from libero.libero.envs import OffScreenRenderEnv
    S = []
    for i in range(50):
        env = None
        try: env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=128, camera_widths=128); S.append(env.get_sim_state())
        except Exception as e: print(f"  {Path(bddl).stem} state {i}: {e}", flush=True)
        finally:
            if env is not None: env.close()
    tmp = out + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z: z.writestr("archive/data.pkl", pickle.dumps(np.array(S))); z.writestr("archive/version", b"1")
    os.replace(tmp, out); return out, len(S)


if __name__ == "__main__":
    import perturbation as P
    cfg = {k: str(PRO / "libero_ood" / f) for k, f in dict(environment="ood_environment.yaml", swap="ood_spatial_relation.yaml", object="ood_object.yaml", language="ood_language.yaml", task="ood_task.yaml").items()}
    jobs = []
    for s in SUITES:                                  # env column: official perturbator, environment only
        bd = OUT / "env/bddl" / f"{s}_env"; idir = OUT / "env/init" / f"{s}_env"; bd.mkdir(parents=True, exist_ok=True); idir.mkdir(parents=True, exist_ok=True)
        for f in sorted((LL / "bddl_files" / s).glob("*.bddl")):
            o = bd / f.name
            if not o.exists(): o.write_text(P.BDDLCombinedPerturbator(cfg).perturb_content(f.read_text(), s, f.stem, P.PerturbFlags(use_environment=True)))
            jobs.append((str(o), str(idir / f"{f.stem}.pruned_init")))
    print(f"env column: {len(jobs)} bddl files; generating 50 init states each ({a.procs} procs)", flush=True)
    with Pool(a.procs) as pool:
        for o, n in pool.imap_unordered(gen_inits, jobs): print(f"  {Path(o).stem}: {n}", flush=True)
    rows = []
    for c, suf in COLS.items():
        for s in SUITES:
            bd = (OUT / "env/bddl" / f"{s}_env") if c == "env" else (LL / "bddl_files" / f"{s}{suf}"); idir = (OUT / "env/init" / f"{s}_env") if c == "env" else (LL / "init_files" / f"{s}{suf}")
            for f in sorted(bd.glob("*.bddl")):
                ini = idir / f"{f.stem}.pruned_init"; assert ini.exists(), ini
                rows.append(dict(column=c, suite=s, name=f.stem, bddl=str(f), init=str(ini), language=lang(f), max_steps=MAXSTEPS[s], pick=None))
    for c in COLS: print(c, sum(r["column"] == c for r in rows), "tasks")
    (OUT / "tasks.json").write_text(json.dumps(rows, indent=1)); print("->", OUT / "tasks.json")
