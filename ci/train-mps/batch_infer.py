"""集中式批量推理服务（供多进程自博弈采样共用一张 GPU 使用）。

设计：
- 每个采样进程（CPU 上跑引擎 + 特征提取）不加载神经网络模型，只在需要打分时把
  (state, hand_ids, hand_feats, act, char) 发给本服务；
- 服务进程独占采样卡（双 T4 时 cuda:0），把同一时刻所有采样进程的请求拼成
  **一个 batch**，一次性做 encode_state + score；
- 训练进程只负责另一张卡（双 T4 时 cuda:1）上的反向传播，并通过 weights_sync.pt
  + 版本号 ver 通知服务进程热更新权重。

这样 GPU0 上只有一个模型实例、每次前向的 batch 维度 = 并发采样进程数（不再是 1），
既省掉了每个 worker 各占一份显存/上下文的开销，也显著提高了采样卡利用率。
"""
from __future__ import annotations

import queue as queue_mod
import sys
from collections import deque
import time
import traceback
from pathlib import Path

import numpy as np
import torch


class BatchInferenceClient:
    """采样进程侧的同步客户端：一次只挂起一个请求，阻塞等待服务返回分数。"""

    def __init__(self, wid: int, req_q, reply_q, timeout: float = 120.0):
        self.wid = int(wid)
        self.req_q = req_q
        self.reply_q = reply_q
        self.timeout = float(timeout)
        self._seq = 0

    def score(self, state: np.ndarray, hand_ids: np.ndarray, hand_feats: np.ndarray,
              act: np.ndarray, char: np.ndarray) -> np.ndarray:
        req_id = self._seq
        self._seq += 1
        msg = (
            self.wid,
            req_id,
            np.ascontiguousarray(state, dtype=np.float32),
            np.ascontiguousarray(hand_ids, dtype=np.int64),
            np.ascontiguousarray(hand_feats, dtype=np.float32),
            np.ascontiguousarray(act, dtype=np.float32),
            np.ascontiguousarray(char, dtype=np.int64),
        )
        deadline = time.monotonic() + self.timeout
        # 请求队列不设上限；若服务进程暂时卡住（例如正在热更新权重），这里会阻塞等回复
        self.req_q.put(msg)
        while True:
            remain = deadline - time.monotonic()
            if remain <= 0:
                raise TimeoutError(
                    f"batch inference timeout after {self.timeout:.1f}s (worker={self.wid}, req={req_id})")
            try:
                rid, scores, err = self.reply_q.get(timeout=remain)
            except queue_mod.Empty:
                raise TimeoutError(
                    f"batch inference timeout after {self.timeout:.1f}s (worker={self.wid}, req={req_id})") from None
            if rid != req_id:
                # 之前超时请求的迟到回复：丢弃
                continue
            if err:
                raise RuntimeError(f"batch inference failed: {err}")
            return scores


def _load_sync_state_dict(path: str):
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        sd = torch.load(path, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    return sd


def batch_infer_server_main(cfg: dict, device: str, req_q, reply_queues: list,
                            ver, wpath: str, stop_ev,
                            max_batch: int = 64, timeout_ms: float = 1.5,
                            stats=None, log_every: int = 200):
    """服务进程入口：独占 device，批量执行来自所有采样 worker 的打分请求。"""
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))

    torch.set_num_threads(1)
    dev = str(device)
    if dev.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"采样卡 {dev} 不可用：torch.cuda.is_available() == False")
        idx = torch.device(dev).index
        torch.cuda.set_device(int(idx or 0))
        dev = f"cuda:{int(idx or 0)}"

    from model import ActionScorerV2  # 与 selfplay_mps / train_mps 使用同一份模型定义

    model = ActionScorerV2(**cfg).to(dev)
    model.eval()

    local_ver = -1
    reloads = 0

    def maybe_reload(force: bool = False) -> bool:
        nonlocal local_ver, reloads
        v = int(ver.value)
        if not force and v == local_ver:
            return True
        try:
            sd = _load_sync_state_dict(wpath)
            model.load_state_dict(sd, strict=True)
            model.eval()
            local_ver = v
            reloads += 1
            if reloads == 1 or reloads % 10 == 0:
                print(f"[采样卡 {dev}] 已加载权重 v={v}（第 {reloads} 次）", flush=True)
            return True
        except Exception as e:  # noqa: BLE001  文件可能正在替换（主进程用 os.replace 保证原子）
            print(f"[采样卡 {dev}] 加载权重失败（v={v}，稍后重试）：{e}", flush=True)
            return False

    # 启动时必须先拿到初始权重；拿不到就不处理请求（避免用随机权重瞎采样）
    while local_ver < 0 and not stop_ev.is_set():
        if maybe_reload(force=True):
            break
        time.sleep(0.05)

    pending: list = []
    got_sentinel = False
    batch_count = 0
    recent_batches: deque[int] = deque(maxlen=max(1, int(log_every or 1)))

    while True:
        if local_ver >= 0:
            maybe_reload()
        try:
            first = req_q.get(timeout=0.2)
        except queue_mod.Empty:
            if stop_ev.is_set() and not pending:
                # 主进程已通知收尾且队列空了；再等一个很短的宽限期防止还有 worker 收尾请求
                continue
            continue
        if first is None:
            break
        pending = [first]
        deadline = time.monotonic() + max(0.0, float(timeout_ms)) / 1000.0
        while len(pending) < max(1, int(max_batch)):
            remain = deadline - time.monotonic()
            if remain <= 0:
                break
            try:
                item = req_q.get(timeout=remain)
            except queue_mod.Empty:
                break
            if item is None:
                got_sentinel = True
                break
            pending.append(item)

        t0 = time.perf_counter()
        try:
            b = len(pending)
            states = torch.from_numpy(np.stack([p[2] for p in pending], axis=0)).float().to(dev)
            hand_ids = torch.from_numpy(np.stack([p[3] for p in pending], axis=0)).long().to(dev)
            hand_feats = torch.from_numpy(np.stack([p[4] for p in pending], axis=0)).float().to(dev)
            ks = [int(p[5].shape[0]) for p in pending]
            acts = torch.from_numpy(np.concatenate([p[5] for p in pending], axis=0)).float().to(dev)
            chars = torch.from_numpy(np.concatenate([p[6] for p in pending], axis=0)).long().to(dev)

            with torch.inference_mode():
                emb = model.encode_state(states, hand_ids, hand_feats)      # [B,d]
                counts = torch.tensor(ks, dtype=torch.long, device=dev)
                emb_rep = torch.repeat_interleave(emb, counts, dim=0)       # [sumK,d]
                cand = model.score(emb_rep, acts, chars)                    # [sumK]
                cand_np = cand.float().cpu().numpy()

            off = 0
            for p, k in zip(pending, ks):
                wid = int(p[0])
                rid = int(p[1])
                scores = cand_np[off:off + k].copy()
                off += k
                reply_queues[wid].put((rid, scores, None))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            batch_count += 1
            recent_batches.append(b)
            if stats is not None:
                stats[0] += 1.0
                stats[1] += float(b)
                stats[2] += float(sum(ks))
                stats[3] += float(elapsed_ms)
                stats[4] = float(reloads)
                stats[5] = float(max(stats[5], b))
            if log_every and batch_count % int(log_every) == 0:
                recent = list(recent_batches)
                print(f"[采样卡 {dev}] {batch_count} 批  最近 {len(recent)} 批平均 batch={sum(recent) / len(recent):.1f} "
                      f"最大={max(recent)}  本批候选={sum(ks)}  本批耗时={elapsed_ms:.2f}ms", flush=True)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            err = f"{type(e).__name__}: {e}"
            for p in pending:
                try:
                    reply_queues[int(p[0])].put((int(p[1]), None, err))
                except Exception:  # noqa: BLE001
                    pass
        finally:
            pending = []

        if got_sentinel:
            break

    # 收尾：把最后可能残留的请求回复掉（若有）后退出
    return
