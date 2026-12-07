"""The ONE place that turns a source demo into everything the generators need.  Every rule below is a bug we actually hit:

R1  Step 0 of a demo is NOT a resting layout. Many demos spawn objects in mid-air (a bottle at z=0.63 that drops to 0.51), so contacts,
    frozen objects, clearances and stability computed on the raw state are wrong. Analysis AND augmentation start from the SETTLED baseline
    (scene.analyze does this; nothing outside this module should read states[0] directly).
R2  Paths are referenced to RESTING poses (segment.rest_index), never index 0, or the whole path is offset by the drop height
    (this made every ketchup grasp 12 cm too low).
R3  Gate: the settled baseline must reproduce the source's resting poses for the objects the path is referenced to. If it does not, the
    demo is skipped with a reason instead of generating garbage.
R4  Gate (run.sample_one): the transport bridge between pick and place phases must not jump vertically; a vertical jump means the two phases
    were referenced to different heights.
"""
import numpy as np
from . import poses as P, scene as SC, segment as S, chain as C

BASELINE_TOL_M, BASELINE_TOL_RAD = 0.015, 0.25


def check_task_match(ad, h5file):
    """Guard: the demo file must belong to the task the adapter was built for (a mismatched pair silently fails every replay)."""
    import json
    try: info = json.loads(h5file["data"].attrs["problem_info"])
    except Exception: return                                   # file without metadata (a hand-made extract): cannot check
    want = " ".join(info.get("language_instruction", "").lower().split())
    have = " ".join(ad.language.lower().split())
    if want and want != have:
        raise ValueError(f"demo file is for '{want}' but the task is '{have}' (wrong --h5 / --task-id pairing)")


def baseline_mismatch(ad, ana, refs):
    """Largest deviation (m, rad, name) between the settled baseline layout and the source's resting poses of the referenced objects."""
    ad.set_state(ana.flat0); worst = (0., 0., None)
    for n, ref in refs.items():
        if n not in ad.all_objects: continue
        T = ad.obj_pose(n); dp = float(np.linalg.norm(T[:3, 3] - ref[:3, 3])); dr = float(P.rot_angle(T[:3, :3], ref[:3, :3]))
        if dp > worst[0] or dr > worst[1]: worst = (max(dp, worst[0]), max(dr, worst[1]), n if dp >= worst[0] else worst[2])
    return worst


def prepare(ad, d):
    """Replay + analyse a source demo. Returns dict(acts, flat0, seg, phases, tr, rec, ana, fix0, avail) or dict(skip=reason)."""
    acts = d["actions"][()]; flat0 = d["states"][0]
    if "model_file" in d.attrs:
        try: ad.load_demo_model(d.attrs["model_file"])
        except Exception: pass          # not loadable: load_demo_model rebuilt the env with the task's own model
    seg = phases = tr = rec = None; use_chain = ad.is_chain or not ad.pick
    if not use_chain:
        rec = S.record_source(ad, flat0, acts)
        if not rec["success"]: return dict(skip="source replay failed")
        try: seg = S.segment(rec, acts)
        except ValueError: use_chain = True                    # never lifted (a shove): multi-phase handling
    if use_chain:
        tr = C.trace(ad, flat0, acts)
        if not tr["success"]: return dict(skip="source replay failed")
        phases = C.derive_phases(ad, tr, acts); rec = dict(success=True, eef=tr["eef"])
        if not phases: return dict(skip="no phases found")
        seg = dict(chain=[{k: (int(v) if isinstance(v, (int, np.integer)) else v) for k, v in ph.items()} for ph in phases])
    ana = SC.analyze(ad, flat0)                                 # settles the baseline (R1)
    refs = dict(tr["ref"]) if tr else {n: rec[k] for n, k in ((ad.pick, "pick_ref"), (ad.target, "target_ref")) if n}
    dp, dr, who = baseline_mismatch(ad, ana, refs)
    if dp > BASELINE_TOL_M or dr > BASELINE_TOL_RAD:           # R3
        return dict(skip=f"settled baseline differs from the source resting layout ({who}: {dp*100:.1f} cm, {np.degrees(dr):.0f} deg)")
    return dict(acts=acts, flat0=flat0, seg=seg, phases=phases, tr=tr, rec=rec, ana=ana, fix0=ad.fixture_poses(), avail=SC.available_ops(ad, ana),
                baseline_dev=dict(m=dp, rad=dr, obj=who))


def check_bridges(steps, tags, max_dz=0.05):
    """R4: raise ValueError if the pick->place transport bridge jumps vertically."""
    z = [T[2, 3] for (T, _), tg in zip(steps, tags) if tg == "bridge_transport"]
    if z and abs(z[-1] - z[0]) > max_dz:
        raise ValueError(f"transport bridge jumps {abs(z[-1]-z[0])*100:.0f} cm vertically (pick and place phases referenced to different heights)")
