#!/usr/bin/env python3
"""Inference and TCP policy server for RAGE-VLA (s1 and n1).

Examples:
  # Quick standalone sanity check (auto-downloads checkpoints from Hugging Face)
  python infer.py --model s1 --demo

  # Run batched TCP policy server from local checkpoints
  python infer.py --ckpt path/to/dit3_s1/best.pt \
      --agent-ckpt path/to/agent_b4v3.pt \
      --wrist-ckpt path/to/wrist_b4v3.pt \
      --serve --port 5555 --compile
"""
import argparse
import os
import queue
import socket
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizer

from rage_vla import TokenBuilder3, build2
from rage_vla import wire

CLIP_MODEL_ID = "wkcn/TinyCLIP-ViT-40M-32-Text-19M-LAION400M"
CLIP_TOKENIZER_ID = "openai/clip-vit-base-patch16"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def resolve_hf_checkpoints(model: str, hf_repo: str):
    """Download RAGE-VLA checkpoints from Hugging Face Hub if not passed explicitly."""
    from huggingface_hub import hf_hub_download

    sub = "dit3_s1" if model == "s1" else "dit3_n1"
    ckpt = hf_hub_download(repo_id=hf_repo, repo_type="dataset", filename=f"dit3_checkpoints/{sub}/best.pt")
    agent = hf_hub_download(repo_id=hf_repo, repo_type="dataset", filename="dit3_checkpoints/perception/agent_b4v3.pt")
    wrist = hf_hub_download(repo_id=hf_repo, repo_type="dataset", filename="dit3_checkpoints/perception/wrist_b4v3.pt")
    return ckpt, agent, wrist


class RageVLAPolicy:
    """End-to-end RAGE-VLA policy wrapper (DINOv3 perception + TinyCLIP + flow-matching DiT)."""

    def __init__(
        self,
        ckpt: str,
        agent_ckpt: str,
        wrist_ckpt: str,
        dino: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        clip_id: str = CLIP_MODEL_ID,
        lang_path: str = "",
        device: str = "cuda",
        steps: int = 10,
        ablate: str = "none",
        compile_models: bool = False,
    ):
        self.dev = device
        self.steps = steps
        self.ablate = ablate
        self.use_amp = str(device).startswith("cuda")
        self.dtype = torch.float16 if self.use_amp else torch.float32

        ck = torch.load(ckpt, map_location=device, weights_only=False)
        self.net = build2(ck["preset"]).to(device)
        self.net.load_state_dict(ck["ema"])
        self.net.eval().requires_grad_(False)
        self.amean = ck["amean"].to(device)
        self.astd = ck["astd"].to(device)

        if ablate in ("no_obj", "no_wrist", "no_img", "no_txt"):
            _ctx = self.net.context
            _k = ablate[3:]
            self.net.context = lambda b, drop=None: _ctx(
                b,
                {
                    g: torch.full((len(b["prop"]),), g == _k, dtype=torch.bool, device=b["prop"].device)
                    for g in ("obj", "wrist", "img", "txt")
                },
            )
        else:
            assert ablate in ("none", "obj_shuffle", "no_pose"), f"Unknown --ablate: {ablate}"
        if ck.get("args", {}).get("obj_input", "full") == "no_pose":
            assert ablate == "no_pose", "Checkpoint trained with --obj-input no_pose requires --ablate no_pose"

        self.tb = TokenBuilder3(agent_ckpt, wrist_ckpt, dino=dino, dev=device)
        self.cm = CLIPModel.from_pretrained(clip_id).to(device).to(self.dtype).eval()
        self.tok = CLIPTokenizer.from_pretrained(CLIP_TOKENIZER_ID)
        self.clip_mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
        self.clip_std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)

        self.table: dict[str, torch.Tensor] = {}
        if lang_path and Path(lang_path).exists():
            L = np.load(lang_path)
            self.table = {
                str(s[0]).strip().lower(): torch.from_numpy(e[0]).to(device).float()
                for s, e in zip(L["strings"], L["emb"])
            }

        if compile_models:
            self.tb.dino = torch.compile(self.tb.dino, dynamic=False)
            self.tb.head = torch.compile(self.tb.head, dynamic=False)
            self.tb.wnet.encode = torch.compile(self.tb.wnet.encode, dynamic=False)
            self.cm.vision_model = torch.compile(self.cm.vision_model, dynamic=False)
            self.net.context = torch.compile(self.net.context, dynamic=False)
            self.net.forward = torch.compile(self.net.forward, dynamic=False)

    @staticmethod
    def _emb_out(o):
        return o if torch.is_tensor(o) else o.pooler_output

    @torch.inference_mode()
    def text_vec(self, instruction: str) -> torch.Tensor:
        k = instruction.strip().lower()
        if k not in self.table:
            bt = self.tok([instruction], padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.dev)
            self.table[k] = self._emb_out(self.cm.get_text_features(**bt))[0].to(self.dtype).float()
        return self.table[k]

    @torch.inference_mode()
    def predict_batch(self, reqs: list[dict]) -> np.ndarray:
        """Predict (B, 20, 7) action chunks from a list of observation dicts."""
        A = np.stack([r["agent_img"] for r in reqs])
        W = np.stack([r["wrist_img"] for r in reqs])
        K = np.stack([r["K"] for r in reqs])
        C = np.stack([r["c2w"] for r in reqs])
        Bs = np.stack([r["base"] for r in reqs])
        assert W.shape[1] == 256 and W.shape[2] == 256, f"Expected 256x256 wrist image, got {W.shape}"

        cls, feat = self.tb.objects_fast(A, K, C, Bs)
        wr = self.tb.wrist_fast(W)

        if self.ablate == "obj_shuffle":
            for i in range(len(cls)):
                v = np.flatnonzero(cls[i] >= 0)
                if len(v) > 1:
                    feat[i, v, :5] = feat[i, np.roll(v, 1), :5]
        elif self.ablate == "no_pose":
            feat[..., :5] = 0

        x = torch.from_numpy(A).to(self.dev).permute(0, 3, 1, 2).float() / 255.0
        x = ((F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1) - self.clip_mean) / self.clip_std).to(self.dtype)
        img = self._emb_out(self.cm.get_image_features(pixel_values=x)).to(self.dtype).float()

        b = dict(
            obj_cls=torch.from_numpy(cls).to(self.dev),
            obj_feat=torch.from_numpy(feat).to(self.dev),
            wrist=wr.float(),
            prop=torch.from_numpy(np.stack([r["prop"] for r in reqs]).astype(np.float32)).to(self.dev),
            img=img,
            txt=torch.stack([self.text_vec(r["instruction"]) for r in reqs]),
        )
        with torch.autocast("cuda", torch.bfloat16, enabled=self.use_amp):
            act = self.net.sample(b, self.steps).float()
        return (act * self.astd + self.amean).cpu().numpy().astype(np.float32)

    def predict(
        self,
        agent_img: np.ndarray,
        wrist_img: np.ndarray,
        K: np.ndarray,
        c2w: np.ndarray,
        base: np.ndarray,
        prop: np.ndarray,
        instruction: str,
    ) -> np.ndarray:
        """Predict a (20, 7) action chunk for a single observation."""
        return self.predict_batch(
            [
                dict(
                    agent_img=agent_img,
                    wrist_img=wrist_img,
                    K=K,
                    c2w=c2w,
                    base=base,
                    prop=prop,
                    instruction=instruction,
                )
            ]
        )[0]


def serve(policy: RageVLAPolicy, port: int, max_batch: int, wait_ms: float, compile_buckets: list[int] | None, ready_file: str):
    Q: queue.Queue = queue.Queue()
    stats = dict(served=0, batches=0)

    def infer_padded(reqs):
        n = len(reqs)
        if compile_buckets:
            nb = next((b for b in compile_buckets if b >= n), n)
            reqs = list(reqs) + [reqs[-1]] * (nb - n)
        return policy.predict_batch(reqs)[:n]

    def batcher():
        while True:
            first = Q.get()
            batch = [first]
            t_end = time.time() + wait_ms / 1000.0
            while len(batch) < max_batch:
                try:
                    batch.append(Q.get_nowait())
                except queue.Empty:
                    break
            while len(batch) < max_batch:
                left = t_end - time.time()
                if left <= 0:
                    break
                try:
                    batch.append(Q.get(timeout=left))
                except queue.Empty:
                    break
            t0 = time.time()
            try:
                out = infer_padded([r for r, _ in batch])
                err = None
            except Exception as e:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                try:
                    out = [infer_padded([r])[0] for r, _ in batch]
                    err = None
                except Exception as e2:
                    out, err = None, repr(e2)
            ms = (time.time() - t0) * 1000.0
            stats["served"] += len(batch)
            stats["batches"] += 1
            for i, (_, box) in enumerate(batch):
                box["res"] = dict(actions=out[i], ms=ms, bs=len(batch)) if err is None else dict(error=err)
                box["ev"].set()

    if compile_buckets:
        dummy = dict(
            agent_img=np.zeros((256, 256, 3), np.uint8),
            wrist_img=np.zeros((256, 256, 3), np.uint8),
            K=np.array([[221.7, 0, 128], [0, 221.7, 128], [0, 0, 1]], np.float32),
            c2w=np.eye(4, dtype=np.float32),
            base=np.zeros(3, np.float32),
            prop=np.zeros(8, np.float32),
            instruction="pick up the bowl",
        )
        for b in compile_buckets:
            infer_padded([dummy] * b)

    threading.Thread(target=batcher, daemon=True).start()
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(64)
    print(f"READY on 127.0.0.1:{port}", flush=True)
    if ready_file:
        Path(ready_file).write_text(str(os.getpid()))

    def handle(conn):
        try:
            while True:
                r = wire.recv(conn)
                if r.get("cmd") == "stats":
                    wire.send(conn, dict(served=stats["served"], batches=stats["batches"]))
                    continue
                box = dict(ev=threading.Event())
                Q.put((r, box))
                box["ev"].wait()
                wire.send(conn, box["res"])
        except (ConnectionError, OSError):
            pass
        finally:
            conn.close()

    while True:
        c, _ = srv.accept()
        threading.Thread(target=handle, args=(c,), daemon=True).start()


def main():
    ap = argparse.ArgumentParser(description="RAGE-VLA (s1 / n1) inference & TCP policy server")
    ap.add_argument("--model", default="s1", choices=["s1", "n1"], help="Auto-download preset from Hugging Face if --ckpt is omitted")
    ap.add_argument("--hf-repo", default="amrit-lal-singh/RageVLA-1")
    ap.add_argument("--ckpt", default="", help="Path to dit3_s1/best.pt or dit3_n1/best.pt")
    ap.add_argument("--agent-ckpt", default="", help="Path to agent_b4v3.pt")
    ap.add_argument("--wrist-ckpt", default="", help="Path to wrist_b4v3.pt")
    ap.add_argument("--dino", default="facebook/dinov3-vitb16-pretrain-lvd1689m")
    ap.add_argument("--clip", default=CLIP_MODEL_ID)
    ap.add_argument("--lang", default="", help="Optional path to lang_clip40m.npz")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=10, help="Flow-matching Euler integration steps")
    ap.add_argument("--ablate", default="none", choices=["none", "no_obj", "no_wrist", "no_img", "no_txt", "obj_shuffle", "no_pose"])
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--demo", action="store_true", help="Run a single dummy inference pass and exit")
    ap.add_argument("--serve", action="store_true", help="Start the batched TCP policy server")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--wait-ms", type=float, default=15.0)
    ap.add_argument("--buckets", default="4,8,16,32")
    ap.add_argument("--ready", default="")
    args = ap.parse_args()

    ckpt, agent_ckpt, wrist_ckpt = args.ckpt, args.agent_ckpt, args.wrist_ckpt
    if not (ckpt and agent_ckpt and wrist_ckpt):
        hf_ckpt, hf_agent, hf_wrist = resolve_hf_checkpoints(args.model, args.hf_repo)
        ckpt = ckpt or hf_ckpt
        agent_ckpt = agent_ckpt or hf_agent
        wrist_ckpt = wrist_ckpt or hf_wrist

    policy = RageVLAPolicy(
        ckpt=ckpt,
        agent_ckpt=agent_ckpt,
        wrist_ckpt=wrist_ckpt,
        dino=args.dino,
        clip_id=args.clip,
        lang_path=args.lang,
        device=args.device,
        steps=args.steps,
        ablate=args.ablate,
        compile_models=args.compile,
    )

    if args.demo or not args.serve:
        t0 = time.time()
        actions = policy.predict(
            agent_img=np.zeros((256, 256, 3), np.uint8),
            wrist_img=np.zeros((256, 256, 3), np.uint8),
            K=np.array([[221.7, 0, 128], [0, 221.7, 128], [0, 0, 1]], np.float32),
            c2w=np.eye(4, dtype=np.float32),
            base=np.zeros(3, np.float32),
            prop=np.zeros(8, np.float32),
            instruction="pick up the bowl and place it on the plate",
        )
        print(f"Predicted action chunk shape={actions.shape}, dtype={actions.dtype}, time={(time.time() - t0)*1000:.1f} ms")
        print("First step action:", np.round(actions[0], 4))

    if args.serve:
        buckets = sorted(int(x) for x in args.buckets.split(",")) if args.compile else None
        serve(policy, args.port, args.max_batch, args.wait_ms, buckets, args.ready)


if __name__ == "__main__":
    main()
