"""训练脚本：BC（示范学习）+ 价值头，支持 v1（ActionScorer）与 v2（ActionScorerV2）。
终端：python3 -m ai.train --arch v2 --epochs 3 --chunks 'dir/*.npz' --out ai/checkpoints/bc_v2.pt
"""
from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import ActionScorer, ActionScorerV2

DATA_DIR = Path(__file__).resolve().parent / "data" / "chunks"
BASE_KEYS = ("state", "act", "char", "negs", "negc", "weight", "value")
EXTRA_KEYS = ("hand_ids", "hand_feats")


def load_dataset(paths: list[str]) -> dict:
    buckets: dict[str, list] = {k: [] for k in BASE_KEYS + EXTRA_KEYS}
    has_extra = None
    for p in paths:
        with np.load(p) as z:
            keys = set(z.files)
            if has_extra is None:
                has_extra = all(k in keys for k in EXTRA_KEYS)
            for k in BASE_KEYS:
                buckets[k].append(z[k])
            if has_extra:
                for k in EXTRA_KEYS:
                    buckets[k].append(z[k])
    if not buckets["state"]:
        return {}
    out = {
        "state": torch.from_numpy(np.concatenate(buckets["state"])),
        "act": torch.from_numpy(np.concatenate(buckets["act"])),
        "char": torch.from_numpy(np.concatenate(buckets["char"])).long(),
        "negs": torch.from_numpy(np.concatenate(buckets["negs"])),
        "negc": torch.from_numpy(np.concatenate(buckets["negc"])).long(),
        "weight": torch.from_numpy(np.concatenate(buckets["weight"])),
        "value": torch.from_numpy(np.concatenate(buckets["value"])),
    }
    if has_extra:
        out["hand_ids"] = torch.from_numpy(np.concatenate(buckets["hand_ids"])).long()
        out["hand_feats"] = torch.from_numpy(np.concatenate(buckets["hand_feats"]))
    return out


def _encode(model, st, hand_ids=None, hand_feats=None):
    if getattr(model, "arch", 1) == 2:
        return model.encode_state(st, hand_ids, hand_feats.float())
    return st


def _batch_tensors(data: dict, idx: torch.Tensor):
    model = data["_model"]
    st = data["state"][idx].float()
    a = data["act"][idx].float()                    # [B,A]
    c = data["char"][idx]                           # [B]
    negs = data["negs"][idx].float()                # [B,M,A]
    negc = data["negc"][idx]                        # [B,M]
    b, m, _ = negs.shape
    act_all = torch.cat([a.unsqueeze(1), negs], dim=1)   # [B,1+M,A]
    char_all = torch.cat([c.unsqueeze(1), negc], dim=1)  # [B,1+M]
    if getattr(model, "arch", 1) == 2:
        emb = model.encode_state(st, data["hand_ids"][idx], data["hand_feats"][idx].float())   # [B,d]
    else:
        emb = st
    emb_rep = emb.unsqueeze(1).expand(b, m + 1, -1).reshape(b * (m + 1), -1)
    scores = model.score(emb_rep, act_all.reshape(b * (m + 1), -1), char_all.reshape(-1))
    scores = scores.reshape(b, m + 1)
    w = data["weight"][idx].float()
    y = data["value"][idx].float()
    return emb, scores, w, y


def train_epochs(model: ActionScorer | ActionScorerV2, dataset: dict, epochs: int = 1, batch: int = 256,
                 lr: float = 1e-3, value_w: float = 0.5, weight_decay: float = 1e-4,
                 seed: int = 0, log=None, grad_clip: float = 2.0) -> dict:
    n = dataset["state"].shape[0]
    if n == 0:
        return {"loss": 0.0}
    dataset["_model"] = model
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = torch.Generator().manual_seed(seed)
    model.train()
    tot = {"ce": 0.0, "v": 0.0, "acc": 0.0, "n": 0}
    t0 = time.time()
    for ep in range(epochs):
        ep_ce = ep_v = ep_acc = 0.0
        cnt = 0
        perm = torch.randperm(n, generator=rng)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            if idx.numel() < 8:
                continue
            emb, scores, w, y = _batch_tensors(dataset, idx)
            logp = torch.log_softmax(scores, dim=1)
            loss_ce = -(logp[:, 0] * w).sum() / w.sum().clamp(min=1e-6)
            v = model.value(emb)
            loss_v = F.binary_cross_entropy_with_logits(v, y, weight=w)
            loss = loss_ce + value_w * loss_v
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            ep_ce += float(loss_ce.detach()); ep_v += float(loss_v.detach())
            ep_acc += float((scores.argmax(dim=1) == 0).float().mean())
            cnt += 1
        if cnt:
            ep_ce /= cnt; ep_v /= cnt; ep_acc /= cnt
        tot["ce"] += ep_ce; tot["v"] += ep_v; tot["acc"] += ep_acc; tot["n"] += 1
        if log:
            log(f"    epoch {ep + 1}/{epochs}: ce {ep_ce:.3f} v {ep_v:.3f} top1 {ep_acc:.3f} ({time.time() - t0:.1f}s)")
    model.eval()
    dataset.pop("_model", None)
    e = max(1, tot["n"])
    stats = {"loss_ce": tot["ce"] / e, "loss_v": tot["v"] / e, "acc": tot["acc"] / e}
    return {"loss_ce": stats["loss_ce"], "loss_v": stats["loss_v"], "acc": stats["acc"],
            "seconds": round(time.time() - t0, 1), "samples": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default=str(DATA_DIR / "*.npz"))
    ap.add_argument("--out", default="ai/checkpoints/bc_first.pt")
    ap.add_argument("--arch", type=int, default=2, choices=[1, 2])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from engine.assets import get_assets
    from .features import FeatureSpec
    spec = FeatureSpec(get_assets())
    paths = sorted(glob.glob(args.chunks))
    print(f"chunks: {len(paths)}")
    data = load_dataset(paths)
    print(f"samples: {data['state'].shape[0]}")
    torch.manual_seed(args.seed)
    if args.arch == 2:
        model = ActionScorerV2(spec.state_dim, spec.act_dim, spec.n_chars, d=args.d, layers=args.layers, hidden=args.hidden)
    else:
        model = ActionScorer(spec.state_dim, spec.act_dim, spec.n_chars, hidden=384)
    print(f"params: {model.n_params():,}")
    res = train_epochs(model, data, epochs=args.epochs, batch=args.batch, lr=args.lr,
                       seed=args.seed, log=print)
    print("train:", res)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out, meta={"samples": int(data["state"].shape[0]), "epochs": args.epochs})
    print("saved", args.out)


if __name__ == "__main__":
    main()