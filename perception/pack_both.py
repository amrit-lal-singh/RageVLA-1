#!/usr/bin/env python3
"""Pack outputs/wrist_data/frames_both/*.npz (+ optional extra dirs) into outputs/wrist_data/pack_both/:
  img.npy (N,224,224,3) + cls/pur/dep/dmask/dmask_all/is_gripper/is_near/dep64/mask64/mask64_all/grip64/near64 .npy  (wrist; same as pack_wrist.py plus the extras)
  agent_img.npy (N,256,256,3) uint8
  agent_labels.pkl = dict(labels=[list of objs per row, train_all.py format; objects of a class outside the 33 are dropped], eef=[per row], meta=[dict(K,c2w,w2c,suite,task,mode='traj')], classes)
  keys.json: [stem, 'job|attempt', suite, task] per row, same row order for everything (validation split: md5('stem|job|attempt') % 20 == 0).
Usage: pack_both.py [--src DIR ...] [--out DIR]"""
import argparse, glob, json, pickle
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("--src", nargs="*", default=[str(ROOT / "outputs/wrist_data/frames_both")]); ap.add_argument("--out", default=str(ROOT / "outputs/wrist_data/pack_both")); a = ap.parse_args()
PK = Path(a.out); PK.mkdir(parents=True, exist_ok=True)
files = sorted(f for d in a.src for f in glob.glob(d + "/*.npz")); n = [len(np.load(f)["cls"]) for f in files]; N = sum(n); print(len(files), "files", N, "rows", flush=True)
classes = json.load(open(ROOT / "outputs/vision_data/classes_train.json"))
img = np.lib.format.open_memmap(PK / "img.npy", mode="w+", dtype=np.uint8, shape=(N, 224, 224, 3)); aimg = np.lib.format.open_memmap(PK / "agent_img.npy", mode="w+", dtype=np.uint8, shape=(N, 256, 256, 3))
small = {k: [] for k in ("cls", "pur", "dep", "dmask", "dmask_all", "is_gripper", "is_near", "dep64", "mask64", "mask64_all", "grip64", "near64")}
keys, labels, eef, meta = [], [], [], []; o = 0; dropped = 0
for fi, (f, m) in enumerate(zip(files, n)):
    z = np.load(f); img[o:o + m] = z["img"]; aimg[o:o + m] = z["agent_img"]; o += m
    for k in small: small[k].append(z[k])
    info = json.loads(str(z["info"])); cam = json.loads(str(z["agent_cam"])); L = json.loads(str(z["agent_labels"])); E = json.loads(str(z["agent_eef"]))
    for i, ob, ee in zip(info, L, E):
        keys.append([Path(f).stem, f"{i[2]}|{i[3]}", i[0], i[1]]); good = [x for x in ob if x["c"] >= 0]; dropped += len(ob) - len(good); labels.append(good); eef.append(ee)
        meta.append(dict(K=cam["K"], c2w=cam["c2w"], w2c=cam["w2c"], suite=i[0], task=i[1], mode="traj"))
    if fi % 20 == 0: print(fi, "/", len(files), flush=True)
img.flush(); aimg.flush()
for k, v in small.items(): np.save(PK / f"{k}.npy", np.concatenate(v))
(PK / "keys.json").write_text(json.dumps(keys)); pickle.dump(dict(labels=labels, eef=eef, meta=meta, classes=classes), open(PK / "agent_labels.pkl", "wb"))
print("packed", N, "rows ->", PK, "; objects of non-listed classes dropped:", dropped)
