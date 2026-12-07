# RAGE-VLA (`s1` & `n1`)

> **Stop Memorizing LIBERO: Openly Augmented Data and Object-Centric Perception for Policies That Survive Perturbation**  
> *Amrit Lal Singh, Smarak Kanjilal*

[![Hugging Face Dataset & Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-RageVLA--1-yellow)](https://huggingface.co/datasets/amrit-lal-singh/RageVLA-1)

**RAGE-VLA** (*Robust Augmentation with Grounded Encoding*) is an object-centric, flow-matching Vision-Language-Action (VLA) policy trained from scratch on openly augmented LIBERO demonstrations. With **0.21B–0.27B total parameters**, RAGE-VLA sets a new state of the art among VLA policies on **LIBERO-PRO** (**0.73** mean across all 20 perturbation cells), outperforming 3B–7B pretrained VLAs on position and task perturbations.

---

## Overview

Most published VLAs score >90% on standard LIBERO yet collapse on **LIBERO-PRO** when objects move (`Pos`) or the task changes (`Task`). Instead of scaling a monolithic VLM, RAGE-VLA pairs **general scene augmentation** with **grounded perception**:

1. **Frozen DINOv3 ViT-B/16** (`facebook/dinov3-vitb16-pretrain-lvd1689m`) extracts multi-layer patch features.
2. **Agentview 3D Object + Gripper Head (`agent_b4v3.pt`)**: A lightweight CenterNet-style head on DINOv3 layers `[4, 8, 12]` predicts a `32×32` grid (stride `8 px`) of object/gripper heatmaps, sub-cell `(u, v)` offsets, yaw `(sin, cos)`, and world-frame height `z` (in meters, MuJoCo world origin `Z = 0`). Ray-plane intersection with `(K, c2w)` and subtraction of `base` yields up to `16` robot-base-frame object tokens `[x, y, z, sin, cos, score]`.
3. **Wrist Bottleneck Adapter (`wrist_b4v3.pt`)**: Compresses the `256×256` eye-in-hand DINOv3 patch tokens into `8 × 32` compact bottleneck tokens encoding local geometry and depth.
4. **TinyCLIP-ViT-40M/32** (`wkcn/TinyCLIP-ViT-40M-32-Text-19M-LAION400M`) provides one `512`-D image embedding and one `512`-D instruction embedding.
5. **Flow-Matching DiT (`s1` / `n1`)**: A PixArt-$\alpha$-style diffusion transformer (`adaLN-single` + QK-norm + 2–4 context mixing layers) predicts a `20 × 7` action chunk via 10-step Euler integration (first 10 steps executed per replan).

---

## Results on LIBERO-PRO

Mean success rate across 20 LIBERO-PRO cells (500 episodes per cell = 10 tasks × 50 initial states; 12,000 episodes total):

| Model | Goal (Obj / Pos / Sem / Task / Env) | Spatial (Obj / Pos / Sem / Task / Env) | 10 (Obj / Pos / Sem / Task / Env) | Object (Obj / Pos / Sem / Task / Env) | **Total** |
|---|---|---|---|---|---|
| OpenVLA | 0.96 / 0.00 / 0.98 / 0.00 / 0.98 | 0.97 / 0.00 / 0.97 / 0.00 / 0.89 | 0.81 / 0.00 / 0.96 / 0.00 / 0.85 | 0.98 / 0.00 / 0.98 / 0.00 / 0.00 | 0.52 |
| $\pi_0$ | 0.94 / 0.00 / 0.93 / 0.00 / 0.39 | 0.95 / 0.00 / 0.97 / 0.00 / 0.60 | 0.79 / 0.00 / 0.82 / 0.00 / 0.27 | 0.94 / 0.00 / 0.90 / 0.00 / 0.29 | 0.44 |
| $\pi_{0.5}$ | 0.97 / 0.38 / 0.97 / 0.00 / 0.46 | 0.97 / 0.20 / 0.97 / 0.01 / 0.46 | 0.92 / 0.08 / 0.93 / 0.01 / 0.46 | 0.98 / 0.17 / 0.96 / 0.01 / 0.73 | 0.53 |
| MolmoAct | 0.68 / 0.00 / 0.85 / 0.00 / – | 0.90 / 0.00 / 0.88 / 0.00 / – | 0.54 / 0.00 / 0.74 / 0.06 / – | 0.92 / 0.06 / 0.96 / 0.00 / – | 0.41 |
| NORA | 0.58 / 0.00 / 0.88 / 0.00 / – | 0.92 / 0.00 / 0.91 / 0.00 / – | 0.46 / 0.00 / 0.74 / 0.00 / – | 0.86 / 0.00 / 0.92 / 0.00 / – | 0.40 |
| X-VLA | 0.68 / 0.01 / 0.98 / 0.09 / – | 0.97 / 0.00 / 0.96 / 0.00 / – | 0.62 / 0.00 / 0.95 / 0.10 / – | 0.89 / 0.02 / 0.98 / 0.08 / – | 0.46 |
| **RAGE-VLA `s1`** (`384×12`, 35M DiT) | 0.72 / 0.36 / 0.95 / 0.20 / 0.84 | 0.92 / 0.53 / 0.90 / 0.51 / 0.86 | 0.45 / 0.51 / 0.88 / 0.42 / 0.86 | 0.78 / 0.94 / 0.99 / 0.96 / 0.87 | **0.72** (`0.723`) |
| **RAGE-VLA `n1`** (`512×20`, 101M DiT) | 0.79 / 0.38 / 0.95 / 0.17 / 0.85 | 0.94 / 0.62 / 0.84 / 0.54 / 0.94 | 0.48 / 0.43 / 0.91 / 0.38 / 0.88 | 0.68 / 0.96 / 0.99 / 0.96 / 0.87 | **0.73** (`0.727`) |

Standard LIBERO (`s1` / `n1`): **95.8% / 97.4%** (Goal), **95.8% / 94.8%** (Spatial), **95.0% / 92.2%** (10), **97.6% / 98.4%** (Object).

---

## Installation

```bash
pip install -r requirements.txt
```

Checkpoints and precomputed training features are hosted on Hugging Face at [`amrit-lal-singh/RageVLA-1`](https://huggingface.co/datasets/amrit-lal-singh/RageVLA-1):
- `dit3_checkpoints/dit3_s1/best.pt` (`s1` policy)
- `dit3_checkpoints/dit3_n1/best.pt` (`n1` policy)
- `dit3_checkpoints/perception/agent_b4v3.pt` (agentview 3D head)
- `dit3_checkpoints/perception/wrist_b4v3.pt` (wrist bottleneck)

---

## Inference

### 1. Quick Sanity Check (Auto-downloads from Hugging Face)
```bash
python infer.py --model s1 --demo
```

### 2. Python API
```python
from infer import RageVLAPolicy, resolve_hf_checkpoints

ckpt, agent_ckpt, wrist_ckpt = resolve_hf_checkpoints("s1", "amrit-lal-singh/RageVLA-1")
policy = RageVLAPolicy(ckpt=ckpt, agent_ckpt=agent_ckpt, wrist_ckpt=wrist_ckpt, device="cuda")

actions = policy.predict(
    agent_img=agent_rgb_256,   # (256, 256, 3) uint8, upright
    wrist_img=wrist_rgb_256,   # (256, 256, 3) uint8, native 256x256
    K=K_3x3,                   # (3, 3) float32/64 OpenCV camera intrinsics
    c2w=c2w_4x4,               # (4, 4) float32/64 OpenCV camera-to-world
    base=robot_base_xyz,       # (3,) float32/64 robot base in world frame
    prop=proprio_8d,           # (8,) float32 [eef_pos(3), axis_angle(3), gripper(2)]
    instruction="pick up the bowl and place it on the plate",
)  # -> (20, 7) float32 action chunk
```

### 3. Batched TCP Policy Server (for LIBERO / LIBERO-PRO rollouts)
```bash
python infer.py --model s1 --serve --port 5555 --compile
```

---

## Training (`s1` & `n1`)

Download `dit3_data/` from [`amrit-lal-singh/RageVLA-1`](https://huggingface.co/datasets/amrit-lal-singh/RageVLA-1) and run:

```bash
# Train RAGE-VLA s1 (384x12, ~35M DiT)
python train.py --name s1 --preset 384x12 --data-dir ./dit3_data \
    --batches b4v3:feat,b4v3_new_ise:feat,b4v3_new_hpc:feat \
    --test-batches b4v3_test_r3:feat --epochs 30 --bs 512 --lr 3e-4 --compile

# Train RAGE-VLA n1 (512x20, ~101M DiT)
python train.py --name n1 --preset 512x20 --data-dir ./dit3_data \
    --batches b4v3:feat,b4v3_new_ise:feat,b4v3_new_hpc:feat \
    --test-batches b4v3_test_r3:feat --epochs 30 --bs 512 --lr 3e-4 --compile
```

---

## Perception & Coordinate Conventions

- **Camera Convention:** OpenCV (`+X` right, `+Y` down, `+Z` forward; `c2w` maps camera coordinates to world coordinates).
- **Height Target (`z`):** Raw MuJoCo world-frame `Z` in meters (`Z = 0` at the world floor/ground plane; no scale, offset, or rounding).
- **Pixel Decoding:** Grid stride `S_CELL = 8.0` px (`u = (x + off_x) * 8.0`, `v = (y + off_y) * 8.0`), ray-plane intersected at `z` and shifted by `-base` into the robot-base frame.
- **Gripper Channel:** Appended as the last heatmap channel (`index = len(classes)`, `ykind = two_fold`) and competes by score for one of the `16` object slots.

---

## Repository Structure & Full Pipeline

- `infer.py` — Standalone `RageVLAPolicy` Python API, `--demo` check, and `--serve` batched TCP policy server.
- `train.py` — Flow-matching DiT training (`s1` `384x12` and `n1` `512x20`) on `dit3_data/`.
- `rage_vla/` — Core model and perception modules (`dit.py`, `perception.py`, `symmetry.py`, `wire.py`).
- `augment/` — LIBERO trajectory augmentation pipeline (re-layouts, fixture swaps, scene/surface transplants, and `paraphrases/`).
- `perception/` — Perception adapter training (`train_agent3.py`, `train_wrist4.py`), MuJoCo view rendering (`prep_views.py`, `render_pack.py`, `pack_both.py`), and DiT3 feature extraction (`pipeline3.py`).
- `eval/` — LIBERO / LIBERO-PRO rollout evaluation harness (`run_eval.py`, `rollout_worker.py`, `build_pro_table.py`, `pro_table_summary.py`).

