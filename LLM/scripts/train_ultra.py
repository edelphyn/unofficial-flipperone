#!/usr/bin/env python3
"""LoRA fine-tune of a Delphyn Ultra model (ultra_spec.py: Atlantic = Laguna S 2.1, Pacific = gpt-oss-120b,
Indian = Mistral Small 4) on a Mac with MLX.

v0.2 (user 2026-12-09): no time cap by default. Every model trains its full schedule (one pass over its
data sample, the cosine schedule sized to that), the same as the full v0.1 runs.

Optional --max-hours (v0.1 used 2 h for every Ultra) caps the training time instead:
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
  envs/mac/bin/python scripts/train_ultra.py --model ultra_pacific     # base, data, output and LoRA layers from ultra_spec
Writes <out>/adapters.safetensors (+ adapter_config.json), status.json, metrics.jsonl, DONE.
"""
import argparse
import json
import math
import os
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
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
import ultra_spec  # noqa: E402
STOP = {"requested": False}


def load_examples(path):
    z = np.load(path)
    meta = json.loads(bytes(z["meta"]).decode())

    def split(p):
        ids, mask, off = z[f"{p}_ids"], z[f"{p}_mask"], z[f"{p}_offsets"]
        return [(ids[a:b].astype(np.int32), mask[a:b].astype(np.float32)) for a, b in zip(off[:-1], off[1:])]
    return split("train"), split("eval"), meta


LOSS_CHUNK = {"n": 1024}  # positions per lm_head chunk (main() sets it; 0 = whole sequence at once)


def loss_sum(model, ids, mask):
    """Summed cross entropy over trained (assistant) tokens, and their count.
    Chunked: the lm_head + cross entropy run on LOSS_CHUNK positions at a time and are recomputed in backward,
    so the full fp32 logits (16K positions x 201K vocab = 13 GB for gpt-oss) never exist at once. Same math."""
    x = mx.array(ids)[None]
    tgt = x[:, 1:]
    m = mx.array(mask)[None, 1:]  # label at position t+1 predicted from t, as transformers shifts
    n = LOSS_CHUNK["n"]
    if n and hasattr(model, "lm_head") and hasattr(model, "model") and tgt.shape[1] > n:
        h = model.model(x[:, :-1])
        head = model.lm_head
        def part(t, w):  # targets and weights are constants: only the hidden states are differentiated
            return mx.checkpoint(lambda hc: (nn.losses.cross_entropy(head(hc).astype(mx.float32), t,
                                                                     reduction="none") * w).sum())
        total = mx.array(0.0)
        for a in range(0, tgt.shape[1], n):
            total = total + part(tgt[:, a:a + n], m[:, a:a + n])(h[:, a:a + n])
        return total, m.sum()
    logits = model(x[:, :-1]).astype(mx.float32)
    ce = nn.losses.cross_entropy(logits, tgt, reduction="none") * m
    return ce.sum(), m.sum()


def memory_guard(min_gb=6.0, period=0.5):
    """Exit at once if the machine is about to run out of memory. On unified-memory machines (the Spark's GB10)
    the GPU's allocations aren't capped by cgroups, and running out freezes the whole machine (ssh and
    tailscaled included, 2026-12-08), so the process checks MemAvailable itself and leaves first."""
    import os
    import threading

    def run():
        while True:
            try:
                with open("/proc/meminfo") as f:
                    avail = next(int(x.split()[1]) for x in f if x.startswith("MemAvailable")) / 1e6
            except (OSError, StopIteration):
                return  # not Linux (the Mac): nothing to watch
            if avail < min_gb:
                print(f"[ultra-train] MEMORY GUARD: only {avail:.1f} GB available (< {min_gb} GB): exiting",
                      flush=True)
                os._exit(3)
            time.sleep(period)
    threading.Thread(target=run, daemon=True).start()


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
        return self.budget - self.used if self.budget else float("inf")


def sink_free_sdpa(orig):
    """gpt-oss's attention sinks, without MLX's fused sinks argument (its backward pass is not implemented:
    "[ScaledDotProductAttentionVJP] NYI: attention sinks"). A sink is a per-head logit in the softmax
    denominator with no value: the same as one extra key that every query sees, whose score is the sink and
    whose value is zero. Built with one extra head dimension: queries get sink/scale there, the extra key
    gets 1 (scaled score = sink), real keys get 0 (scores unchanged). Placed first, so the causal mask
    (aligned to the last key) and sliding-window masks (one always-visible column added) still hold."""
    def sdpa(q, k, v, cache, scale, mask, sinks=None):
        if sinks is None:
            return orig(q, k, v, cache, scale, mask=mask)
        B, Hq, L, D = q.shape
        Hkv = k.shape[1]
        dt = q.dtype
        # zero-padded to a head dim with a fused kernel (D + 1 = 65 has none, and MLX's fallback builds the full
        # score matrix: 64 heads x 16K x 16K in fp32 for one layer). Zeros change no score: same result.
        P = -(-(D + 1) // 16) * 16 - (D + 1)  # 64 -> 15 zeros (head dim 80)
        sk = (sinks.astype(mx.float32) / scale).astype(dt)[None, :, None, None]
        q2 = mx.concatenate([q, mx.broadcast_to(sk, (B, Hq, L, 1)), mx.zeros((B, Hq, L, P), dt)], axis=-1)
        k2 = mx.concatenate([mx.concatenate([mx.zeros((B, Hkv, 1, D), dt), mx.ones((B, Hkv, 1, 1), dt)], axis=-1),
                             mx.concatenate([k, mx.zeros((B, Hkv, k.shape[2], 1), dt)], axis=-1)], axis=2)
        k2 = mx.concatenate([k2, mx.zeros(k2.shape[:-1] + (P,), dt)], axis=-1)
        v2 = mx.concatenate([mx.zeros((B, Hkv, 1, D), dt), v], axis=2)
        W, C = WINDOW["n"], 1024
        if isinstance(mask, mx.array) and W and k.shape[2] == L and L > C:
            # sliding-window layer (training: no cache): 1,024 queries at a time against only the keys their window
            # can see (plus the sink), instead of an L x L mask the kernel expands per head (quadratic memory).
            # The dropped mask entries are all masked anyway (key j is visible to query i only if i-W < j <= i).
            outs = []
            for a in range(0, L, C):
                b = min(a + C, L)
                s0 = max(0, a - W + 1)
                kc = mx.concatenate([k2[:, :, :1], k2[:, :, 1 + s0:1 + b]], axis=2)
                vc = mx.concatenate([v2[:, :, :1], v2[:, :, 1 + s0:1 + b]], axis=2)
                mb = mask[..., a:b, s0:b]
                col = mx.ones(mb.shape[:-1] + (1,), mx.bool_) if mb.dtype == mx.bool_ else \
                    mx.zeros(mb.shape[:-1] + (1,), mb.dtype)
                outs.append(mx.fast.scaled_dot_product_attention(q2[:, :, a:b], kc, vc, scale=scale,
                                                                 mask=mx.concatenate([col, mb], axis=-1)))
            return mx.concatenate(outs, axis=2)
        if isinstance(mask, mx.array):
            col = mx.ones(mask.shape[:-1] + (1,), mx.bool_) if mask.dtype == mx.bool_ else \
                mx.zeros(mask.shape[:-1] + (1,), mask.dtype)
            mask = mx.concatenate([col, mask], axis=-1)
        return mx.fast.scaled_dot_product_attention(q2, k2, v2, scale=scale, mask=mask)
    return sdpa


WINDOW = {"n": 0}  # gpt-oss sliding window (patch_for_training sets it)


def patch_for_training(model):
    """Model-specific changes needed only for training (the forward results are unchanged)."""
    if getattr(model, "model_type", None) == "gpt_oss" or type(model).__module__.endswith("gpt_oss"):
        import mlx_lm.models.gpt_oss as g
        g.scaled_dot_product_attention = sink_free_sdpa(g.scaled_dot_product_attention)
        WINDOW["n"] = getattr(model.args, "sliding_window", 0) or 0
        print("[ultra-train] gpt-oss: attention sinks computed as an extra key (trainable)", flush=True)


def evaluate(model, eval_set):
    tot = n = 0.0
    for ids, mask in eval_set:
        s, c = loss_sum(model, ids, mask)
        mx.eval(s, c)
        tot, n = tot + s.item(), n + c.item()
    return tot / max(1.0, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ultra", choices=ultra_spec.ORDER)
    ap.add_argument("--base")
    ap.add_argument("--data")
    ap.add_argument("--out")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="optional cap on training time (default: none, the full schedule; v0.2, user 2026-12-09)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loss-chunk", type=int, default=1024, help="lm_head positions per chunk (0 = off)")
    ap.add_argument("--max-len", type=int, default=int(os.environ.get("ULTRA_MAX_LEN", 0)),
                    help="skip examples longer than this (0 = none; env ULTRA_MAX_LEN)")
    ap.add_argument("--calibrate-steps", type=int, default=4, help="steps timed before fitting the schedule")
    a = ap.parse_args()
    memory_guard()
    if sys.platform != "darwin":  # unified memory (the Spark): freed buffers go back to the system, not MLX's cache
        mx.set_cache_limit(4 << 30)
    LOSS_CHUNK["n"] = a.loss_chunk
    sp = ultra_spec.spec(a.model)
    a.base, a.data, a.out = a.base or str(sp["base_path"]), a.data or str(sp["tokens"]), a.out or str(sp["run_path"])
    keys = sp["keys"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def on_term(*_):
        STOP["requested"] = True
        print("[ultra-train] stop requested: saving the adapters after this step", flush=True)
    signal.signal(signal.SIGTERM, on_term)

    from mlx_lm import load
    from mlx_lm.tuner.trainer import grad_checkpoint
    from mlx_lm.tuner.utils import linear_to_lora_layers

    train_set, eval_set, meta = load_examples(a.data)
    if a.max_len:  # memory-limited machines (the Spark: 8,192 fits; 1-3% of the examples are longer)
        n0 = len(train_set)
        train_set = [x for x in train_set if len(x[0]) <= a.max_len]
        eval_set = [x for x in eval_set if len(x[0]) <= a.max_len]
        meta = dict(meta, train_examples=len(train_set), train_tokens=sum(len(x[0]) for x in train_set))
        print(f"[ultra-train] --max-len {a.max_len}: skipped {n0 - len(train_set)} longer training examples", flush=True)
    print(f"[ultra-train] data: {meta['train_examples']} examples, {meta['train_tokens'] / 1e6:.1f}M tokens "
          f"({meta['sample_frac']:.0%} sample), eval {len(eval_set)}", flush=True)
    base_f = out / "eval_base.json"
    base_ok = base_f.exists() and json.loads(base_f.read_text()).get("n") == len(eval_set)
    if (out / "DONE").exists() and base_ok:
        print(f"[ultra-train] {out} already finished (DONE)", flush=True)
        return
    t = time.time()
    model, _ = load(a.base)
    print(f"[ultra-train] loaded {a.base} in {time.time() - t:.0f}s", flush=True)
    patch_for_training(model)
    model.freeze()
    cfg = {"rank": a.rank, "scale": a.alpha / a.rank, "dropout": 0.0, "keys": keys}
    linear_to_lora_layers(model, len(model.layers), cfg)
    n_lora = sum(1 for k, _ in tree_flatten(model.trainable_parameters()) if k.endswith("lora_a"))
    assert n_lora >= len(model.layers), f"only {n_lora} LoRA layers for {len(model.layers)} blocks: keys don't match"
    (out / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "num_layers": len(model.layers), "lora_parameters": cfg,
        "base": Path(a.base).name, "max_hours": a.max_hours}, indent=1))
    if not base_ok:  # before the adapters load: fresh LoRA layers are zero, so this is exactly the base model
        t = time.time()
        model.eval()
        base_eval = evaluate(model, eval_set)
        base_f.write_text(json.dumps({"eval_loss": base_eval, "n": len(eval_set)}))
        print(f"[ultra-train] eval loss before training: {base_eval:.4f} on {len(eval_set)} held-out examples "
              f"({time.time() - t:.0f}s, outside the training clock)", flush=True)
        if (out / "DONE").exists():  # trained already; only the baseline was missing or on another eval set
            return
    adapters = out / "adapters.safetensors"
    if adapters.exists():  # resume: the LoRA weights of the last save
        model.load_weights(str(adapters), strict=False)
        print("[ultra-train] resumed adapters from the last save", flush=True)
    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"[ultra-train] trainable LoRA parameters: {n_train / 1e6:.1f}M", flush=True)
    grad_checkpoint(model.layers[0])  # recompute each block in backward (all blocks share the class)
    model.train()

    clock = Clock(out / "timebox.json", a.max_hours * 3600 if a.max_hours else None)
    state_f = out / "train_state.json"
    st = json.loads(state_f.read_text()) if state_f.exists() else {"step": 0, "cursor": 0}
    order = list(range(len(train_set)))
    random.Random(a.seed).shuffle(order)

    avg_len = meta["train_tokens"] / max(1, meta["train_examples"])
    accum = max(1, round(a.batch_tokens / avg_len))
    metrics = (out / "metrics.jsonl").open("a")
    if clock.budget is None and not clock.planned_steps:  # no cap: one full pass, the schedule sized to it
        clock.planned_steps = math.ceil(len(order) / accum)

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
            "progress": round(min(1.0, clock.used / clock.budget if clock.budget else st["step"] / max(1, clock.planned_steps or 1)), 4), "loss": st.get("loss"),
            "eval_loss": st.get("eval_loss"), "minutes_used": round(clock.used / 60, 1),
            "minutes_cap": round(clock.budget / 60, 1) if clock.budget else None, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stop_reason": st.get("stop_reason")}, indent=1))

    last_save = time.time()
    print(f"[ultra-train] {accum} examples per step (~{accum * avg_len:.0f} tokens); " + (
        f"training budget {clock.left() / 60:.1f} of {clock.budget / 60:.0f} min left" if clock.budget else
        f"no time cap: full schedule of {clock.planned_steps} steps"), flush=True)
    while True:
        if STOP["requested"]:
            st["stop_reason"] = "stopped by hand (resume = start again" + ("; the time cap continues)" if clock.budget else ")")
            break
        typical = clock.typical()
        if clock.budget and (clock.left() <= 0 or (typical and clock.left() < typical)):
            st["stop_reason"] = f"time cap: {clock.used / 60:.1f} of {clock.budget / 60:.0f} min used"
            break
        if st["cursor"] >= len(order):
            st["stop_reason"] = f"full schedule: the whole {meta['sample_frac']:.0%} sample was trained"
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
            del g
            if sys.platform != "darwin":  # unified memory: hand freed buffers back now (fragmentation OOM'd at step 5)
                mx.clear_cache()
        grads = tree_map(lambda x: x / max(1.0, cnt), grads)  # sum / trained tokens, as train_sft
        opt.learning_rate = lr_at(st["step"])
        opt.update(model, grads)
        mx.eval(model.trainable_parameters(), opt.state)
        dt = time.time() - t0
        clock.used += dt
        clock.step_times.append(dt)
        st["step"] += 1
        st["loss"] = round(tot / max(1.0, cnt), 4)
        if clock.budget and st["step"] == a.calibrate_steps and not clock.planned_steps:
            clock.planned_steps = st["step"] + int(clock.left() // clock.typical())
            print(f"[ultra-train] {clock.typical():.1f}s per step: schedule fitted to {clock.planned_steps} "
                  f"steps in {clock.budget / 60:.0f} min", flush=True)
        clock.save()  # every step: the budget survives a crash
        metrics.write(json.dumps({"t": time.time(), "step": st["step"], "loss": st["loss"],
                                  "lr": opt.learning_rate.item() if hasattr(opt.learning_rate, "item") else opt.learning_rate,
                                  "tokens": int(cnt), "sec": round(dt, 2), "used_min": round(clock.used / 60, 2)}) + "\n")
        metrics.flush()
        print(f"[ultra-train] step {st['step']}/{clock.planned_steps or '?'} loss {st['loss']:.4f} "
              f"({dt:.1f}s) · {clock.used / 60:.1f}" + (f"/{clock.budget / 60:.0f}" if clock.budget else "") + " min", flush=True)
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
