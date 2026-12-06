#!/usr/bin/env python3
"""LoRA fine-tune of Delphyn Ultra (Laguna S 2.1, 118B MoE) on a Mac with MLX, with a HARD time cap.

Delphyn Ultra trains for at most --max-hours (2 h, user 2026-12-05) of training time, never more:
  * the clock is the time spent in training steps, and it is saved after every step, so a crash and
    restart continue with whatever is left of the 2 hours (they never start a new 2 hours);
  * no step starts unless the time left covers a typical step, so the cap holds to within the
    length of one step (well under a minute);
  * the cosine learning-rate schedule is fitted to the number of steps that fit in the budget
    (measured on the first steps), so the run finishes its schedule instead of being cut off.
Model loading, the held-out evaluations before and after, and saving are outside the training clock.

Same data and loss as the other Delphyn models: data/sft/ultra.tokens.npz from encode_ultra.py
(train_sft.py's encoder and split, 25% sample), loss only on assistant tokens, ~16K tokens per step.
LoRA (rank 16, alpha 32) on attention, the dense first-layer MLP and the shared expert of every MoE
layer; the 256 routed experts and the router stay frozen. bf16 base weights (~235 GB of unified memory).

  envs/mac/bin/python scripts/train_ultra.py --base models/laguna-s-2.1 --out runs/ultra-sft
Writes <out>/adapters.safetensors (+ adapter_config.json), status.json, metrics.jsonl, DONE.
"""
import argparse
import json
import math
import random
import signal
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

ROOT = Path(__file__).resolve().parent.parent
KEYS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",  # the dense first layer
        "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"]
STOP = {"requested": False}


def load_examples(path):
    z = np.load(path)
    meta = json.loads(bytes(z["meta"]).decode())

    def split(p):
        ids, mask, off = z[f"{p}_ids"], z[f"{p}_mask"], z[f"{p}_offsets"]
        return [(ids[a:b].astype(np.int32), mask[a:b].astype(np.float32)) for a, b in zip(off[:-1], off[1:])]
    return split("train"), split("eval"), meta


def loss_sum(model, ids, mask):
    """Summed cross entropy over trained (assistant) tokens, and their count."""
    x = mx.array(ids)[None]
    logits = model(x[:, :-1]).astype(mx.float32)
    tgt = x[:, 1:]
    m = mx.array(mask)[None, 1:]  # label at position t+1 predicted from t, as transformers shifts
    ce = nn.losses.cross_entropy(logits, tgt, reduction="none") * m
    return ce.sum(), m.sum()


class Clock:
    """Training seconds used so far, persisted so restarts can't reset the budget."""

    def __init__(self, path, budget_s):
        self.path, self.budget = path, budget_s
        st = json.loads(path.read_text()) if path.exists() else {}
        self.used = st.get("used_s", 0.0)
        self.step_times = st.get("step_times", [])
        self.planned_steps = st.get("planned_steps")

    def save(self):
        self.path.write_text(json.dumps({"budget_s": self.budget, "used_s": round(self.used, 1),
                                         "step_times": self.step_times[-50:], "planned_steps": self.planned_steps}))

    def typical(self):
        t = sorted(self.step_times[-20:])
        return t[len(t) // 2] if t else 0.0

    def left(self):
        return self.budget - self.used


def evaluate(model, eval_set):
    tot = n = 0.0
    for ids, mask in eval_set:
        s, c = loss_sum(model, ids, mask)
        mx.eval(s, c)
        tot, n = tot + s.item(), n + c.item()
    return tot / max(1.0, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "models/laguna-s-2.1"))
    ap.add_argument("--data", default=str(ROOT / "data/sft/ultra.tokens.npz"))
    ap.add_argument("--out", default=str(ROOT / "runs/ultra-sft"))
    ap.add_argument("--max-hours", type=float, default=2.0, help="HARD cap on training time (default 2 h)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calibrate-steps", type=int, default=4, help="steps timed before fitting the schedule")
    a = ap.parse_args()
    assert a.max_hours <= 2.0, "Delphyn Ultra is capped at 2 hours of training"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print(f"[ultra-train] {out} already finished (DONE)", flush=True)
        return

    def on_term(*_):
        STOP["requested"] = True
        print("[ultra-train] stop requested: saving the adapters after this step", flush=True)
    signal.signal(signal.SIGTERM, on_term)

    from mlx_lm import load
    from mlx_lm.tuner.trainer import grad_checkpoint
    from mlx_lm.tuner.utils import linear_to_lora_layers

    train_set, eval_set, meta = load_examples(a.data)
    print(f"[ultra-train] data: {meta['train_examples']} examples, {meta['train_tokens'] / 1e6:.1f}M tokens "
          f"({meta['sample_frac']:.0%} sample), eval {len(eval_set)}", flush=True)
    t = time.time()
    model, _ = load(a.base)
    print(f"[ultra-train] loaded {a.base} in {time.time() - t:.0f}s", flush=True)
    model.freeze()
    cfg = {"rank": a.rank, "scale": a.alpha / a.rank, "dropout": 0.0, "keys": KEYS}
    linear_to_lora_layers(model, len(model.layers), cfg)
    (out / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "num_layers": len(model.layers), "lora_parameters": cfg,
        "base": Path(a.base).name, "max_hours": a.max_hours}, indent=1))
    adapters = out / "adapters.safetensors"
    if adapters.exists():  # resume: the LoRA weights of the last save
        model.load_weights(str(adapters), strict=False)
        print("[ultra-train] resumed adapters from the last save", flush=True)
    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"[ultra-train] trainable LoRA parameters: {n_train / 1e6:.1f}M", flush=True)
    grad_checkpoint(model.layers[0])  # recompute each block in backward (all blocks share the class)
    model.train()

    clock = Clock(out / "timebox.json", a.max_hours * 3600)
    state_f = out / "train_state.json"
    st = json.loads(state_f.read_text()) if state_f.exists() else {"step": 0, "cursor": 0}
    order = list(range(len(train_set)))
    random.Random(a.seed).shuffle(order)

    avg_len = meta["train_tokens"] / max(1, meta["train_examples"])
    accum = max(1, round(a.batch_tokens / avg_len))
    metrics = (out / "metrics.jsonl").open("a")

    if st["step"] == 0 and not (out / "eval_base.json").exists():
        t = time.time()
        model.eval()
        base_eval = evaluate(model, eval_set)
        model.train()
        (out / "eval_base.json").write_text(json.dumps({"eval_loss": base_eval}))
        print(f"[ultra-train] eval loss before training: {base_eval:.4f} ({time.time() - t:.0f}s, outside the "
              f"training clock)", flush=True)

    opt = optim.AdamW(learning_rate=a.lr, weight_decay=0.0)
    if (out / "optimizer.safetensors").exists():
        opt.init(model.trainable_parameters())
        opt.state = tree_unflatten(list(mx.load(str(out / "optimizer.safetensors")).items()))
    loss_grad = nn.value_and_grad(model, lambda mdl, i, m: loss_sum(mdl, i, m))

    def lr_at(step):
        total = clock.planned_steps or max(step + 1, 10)
        warm = max(1, round(0.03 * total))
        if step < warm:
            return a.lr * (step + 1) / warm
        return a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))

    def save(final=False):
        mx.save_safetensors(str(adapters), dict(tree_flatten(model.trainable_parameters())))
        state_f.write_text(json.dumps(st))
        clock.save()
        (out / "status.json").write_text(json.dumps({
            "phase": "done" if final else ("training" if not STOP["requested"] else "stopping"),
            "step": st["step"], "max_steps": clock.planned_steps or 0,
            "progress": round(min(1.0, clock.used / clock.budget), 4), "loss": st.get("loss"),
            "eval_loss": st.get("eval_loss"), "minutes_used": round(clock.used / 60, 1),
            "minutes_cap": round(clock.budget / 60, 1), "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stop_reason": st.get("stop_reason")}, indent=1))

    last_save = time.time()
    print(f"[ultra-train] {accum} examples per step (~{accum * avg_len:.0f} tokens); training budget "
          f"{clock.left() / 60:.1f} of {clock.budget / 60:.0f} min left", flush=True)
    while True:
        if STOP["requested"]:
            st["stop_reason"] = "stopped by hand (resume = start again; the 2-hour clock continues)"
            break
        typical = clock.typical()
        if clock.left() <= 0 or (typical and clock.left() < typical):
            st["stop_reason"] = f"time cap: {clock.used / 60:.1f} of {clock.budget / 60:.0f} min used"
            break
        if st["cursor"] >= len(order):
            st["stop_reason"] = "data exhausted (the whole 25% sample was trained)"
            break
        t0 = time.time()
        grads, tot, cnt = None, 0.0, 0.0
        for _ in range(accum):
            if st["cursor"] >= len(order):
                break
            ids, mask = train_set[order[st["cursor"]]]
            st["cursor"] += 1
            (s, c), g = loss_grad(model, ids, mask)
            grads = g if grads is None else tree_map(lambda x, y: x + y, grads, g)
            mx.eval(grads, s, c)
            tot, cnt = tot + s.item(), cnt + c.item()
        grads = tree_map(lambda x: x / max(1.0, cnt), grads)  # sum / trained tokens, as train_sft
        opt.learning_rate = lr_at(st["step"])
        opt.update(model, grads)
        mx.eval(model.trainable_parameters(), opt.state)
        dt = time.time() - t0
        clock.used += dt
        clock.step_times.append(dt)
        st["step"] += 1
        st["loss"] = round(tot / max(1.0, cnt), 4)
        if st["step"] == a.calibrate_steps and not clock.planned_steps:
            clock.planned_steps = st["step"] + int(clock.left() // clock.typical())
            print(f"[ultra-train] {clock.typical():.1f}s per step: schedule fitted to {clock.planned_steps} "
                  f"steps in {clock.budget / 60:.0f} min", flush=True)
        clock.save()  # every step: the budget survives a crash
        metrics.write(json.dumps({"t": time.time(), "step": st["step"], "loss": st["loss"],
                                  "lr": opt.learning_rate.item() if hasattr(opt.learning_rate, "item") else opt.learning_rate,
                                  "tokens": int(cnt), "sec": round(dt, 2), "used_min": round(clock.used / 60, 2)}) + "\n")
        metrics.flush()
        print(f"[ultra-train] step {st['step']}/{clock.planned_steps or '?'} loss {st['loss']:.4f} "
              f"({dt:.1f}s) · {clock.used / 60:.1f}/{clock.budget / 60:.0f} min", flush=True)
        if time.time() - last_save > 900:
            save()
            mx.save_safetensors(str(out / "optimizer.safetensors"), dict(tree_flatten(opt.state)))
            last_save = time.time()
    print(f"[ultra-train] stopped at step {st['step']}: {st['stop_reason']}", flush=True)
    save()
    if STOP["requested"]:
        mx.save_safetensors(str(out / "optimizer.safetensors"), dict(tree_flatten(opt.state)))
        return
    t = time.time()
    model.eval()
    st["eval_loss"] = round(evaluate(model, eval_set), 4)
    print(f"[ultra-train] eval loss after training: {st['eval_loss']:.4f} ({time.time() - t:.0f}s, outside the "
          f"training clock)", flush=True)
    save(final=True)
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + f" {st['stop_reason']}\n")
    print("[ultra-train] done", flush=True)


if __name__ == "__main__":
    main()
