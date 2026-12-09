#!/usr/bin/env python3
"""LoRA SFT for the Flipper One models (Gemma 4 E2B/E4B/26B A4B, LFM3, LFM2.5, Granite 4.2 8B, Dory 1.0 4B, Inkling 2 Mini) on the Z13 (ROCm).

Input: data/sft/<model>.jsonl, one conversation per line:
  {"messages": [...OpenAI format...], "tools": [...] | null, "reasoning": [...] | null, "source": ".."}

Loss is computed on assistant turns only. Masks come from rendering the conversation turn by
turn with the model's own chat template (both templates are prefix-stable: checked at startup
on a sample, and every example is checked again while tokenizing).

LoRA targets:
  gemma   - text decoder attention (q/k/v/o) + MLP (gate/up/down); audio/vision frozen.
  inkling - text attention q/k/v/o (.linear) + attention output gate; the 128 MoE experts,
            router and vision tower stay frozen (weights are merged back into the original
            NVFP4 checkpoint for GGUF export by merge_inkling.py).

Usage:
  envs/train/bin/python scripts/train_sft.py --model gemma   [--max-steps 20] [--resume]
  envs/train/bin/python scripts/train_sft.py --model inkling [--with-reasoning]
"""
import os as _os
# ROCm (gfx1151): PyTorch keeps the flash / memory-efficient SDPA kernels off unless this is set,
# and falls back to the slow math path. Must be set before torch is imported.
_os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
import argparse
import glob
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer,
                          Trainer, TrainerCallback, TrainingArguments)

ROOT = Path(__file__).resolve().parent.parent
CFG = {
    "gemma": dict(
        base=ROOT / "models/gemma-4-E2B-it", loader=AutoModelForCausalLM,
        targets=r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
        r=32, alpha=64, lr=1e-4, max_len=16384, batch_tokens=16384, epochs=2),
    "lfm3": dict(  # 4 GB tier, CPU on device; trained with thinking off
        base=ROOT / "models/lfm3-1.7b", loader=AutoModelForCausalLM,
        targets=r"model\.layers\.\d+\.(self_attn\.(q|k|v|o|gate)_proj|conv\.(in|out)_proj|feed_forward\.w[123])",
        r=32, alpha=64, lr=1e-4, max_len=16384, batch_tokens=16384, epochs=2,
        template_kwargs={"enable_thinking": False}),
    "e4b": dict(  # 8 GB escalate target (CPU, GGUF q4_0); same architecture as gemma (E2B)
        base=ROOT / "models/gemma-4-E4B-it", loader=AutoModelForCausalLM,
        targets=r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
        r=32, alpha=64, lr=1e-4, max_len=16384, batch_tokens=16384, epochs=2),
    "granite": dict(  # 8 GB NPU option: Granite 4.2 8B (user 2026-12-05, was 4.1 3B); trained as Granite, folded to Llama for RKLLM
        base=ROOT / "models/granite-4.2-8b", loader=AutoModelForCausalLM,
        targets=r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
        r=32, alpha=64, lr=1e-4, max_len=16384, batch_tokens=16384, epochs=2,
        template_kwargs={"enable_thinking": False}),  # 4.2 is a reasoning model; trained with thinking off
    "lfm25": dict(  # 4 GB NPU default option (Lfm2 architecture, native in RKLLM)
        base=ROOT / "models/lfm2.5-1.2b", loader=AutoModelForCausalLM,
        targets=r"model\.layers\.\d+\.(self_attn\.(q|k|v|out)_proj|conv\.(in|out)_proj|feed_forward\.w[123])",
        r=32, alpha=64, lr=1e-4, max_len=16384, batch_tokens=16384, epochs=2),
    "dory": dict(  # Delphyn Micro/Nano Antarctic (escalation, CPU GGUF). Looped model: 16 input, 40
        # recurrent (run twice per token) and 16 output layers; LoRA on attention (incl. its output
        # gate) and MLP of every layer, so the looped block is adapted in both passes.
        base=ROOT / "models/dory-1.0-4b", loader=AutoModelForCausalLM,
        targets=r"model\.layers\.\d+\.(self_attn\.(q|k|v|o|gate)_proj|mlp\.(gate|up|down)_proj)",
        r=32, alpha=64, lr=1e-4, max_len=16384, batch_tokens=16384, epochs=2,
        template_kwargs={"enable_thinking": False}),
    "ultra": dict(  # Delphyn Ultra (Tiiny, 80 GB): Laguna S 2.1, 118B MoE. Trained on the Mac with MLX by
        # train_ultra.py (hard 2-hour cap); this entry gives the mix its tokenizer and template. LoRA on
        # attention, the dense first-layer MLP and the shared experts; routed experts and router frozen.
        base=ROOT / "models/laguna-s-2.1", loader=AutoModelForCausalLM,
        targets=r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(shared_experts\.)?(gate|up|down)_proj)",
        r=16, alpha=32, lr=5e-5, max_len=16384, batch_tokens=16384, epochs=1,
        template_kwargs={"enable_thinking": False}),
    # Delphyn Ultra Pacific and Indian (user 2026-12-07): also trained on the Mac by train_ultra.py; these
    # entries give encode_ultra.py their tokenizer and template (see ultra_spec.py for the LoRA layers)
    "ultra_pacific": dict(  # gpt-oss-120b: harmony format
        base=ROOT / "models/gpt-oss-120b", loader=AutoModelForCausalLM, targets="", r=16, alpha=32, lr=5e-5,
        max_len=16384, batch_tokens=16384, epochs=1, template_kwargs={"reasoning_effort": "low"},
        # a finished conversation ends its last answer with <|return|>, but the same answer reads <|end|>
        # once later turns follow; earlier answers are trained as they appear in history
        turn_end=("<|return|>", "<|end|>")),
    "ultra_indian": dict(  # Mistral Small 4
        base=ROOT / "models/mistral-small-4", loader=AutoModelForCausalLM, targets="", r=16, alpha=32, lr=5e-5,
        max_len=16384, batch_tokens=16384, epochs=1, template_kwargs={"reasoning_effort": "none"}),
    "gemma26": dict(  # Delphyn Mini Arctic (16 GB escalation, CPU GGUF ~3-bit). MoE: attention + the
        # shared dense MLP get LoRA; the 128 routed experts and the router stay frozen.
        base=ROOT / "models/gemma-4-26B-A4B-it", loader=AutoModelForCausalLM,
        targets=r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
        r=32, alpha=64, lr=5e-5, max_len=8192, batch_tokens=16384, epochs=1,
        gen_prefill="<|channel>thought\n<channel|>"),
    "inkling": dict(
        base=ROOT / "models/inkling-2-mini-bf16", loader=AutoModelForImageTextToText,
        targets=r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.(linear|gate_proj)",
        r=32, alpha=64, lr=5e-5, max_len=8192, batch_tokens=16384, epochs=1),
}


TEMPLATE_KW = {}  # per-model chat template options, set in main()
GEN_PREFILL = {"text": ""}  # per-model, set in main() from CFG["gen_prefill"]
TURN_END = {"swap": None}  # per-model (final-turn end marker, its in-history form), from CFG["turn_end"]
INKLING_LIKE = set()  # template option names the current model understands (reasoning_effort)


def render(tok, msgs, tools, gen_prompt, effort=None):
    kw = dict(TEMPLATE_KW)
    if effort is not None:
        kw["reasoning_effort"] = effort
    return tok.apply_chat_template(msgs, tools=tools or None, tokenize=False,
                                   add_generation_prompt=gen_prompt, **kw)


def encode(tok, rec, max_len, with_reasoning, stats=None):
    """Token ids + labels (-100 outside assistant turns). Returns None if unusable.

    Gemma's template moves narration that accompanies a tool call once a tool response
    follows, so if a conversation isn't prefix-stable it is retried with that narration
    dropped (the tool call itself is what the model must learn)."""
    e = _encode(tok, rec, max_len, with_reasoning, strip_call_text=False)
    if e == "unstable":
        e = _encode(tok, rec, max_len, with_reasoning, strip_call_text=True)
        if stats is not None and isinstance(e, dict):
            stats["stripped_call_text"] = stats.get("stripped_call_text", 0) + 1
    return e if isinstance(e, dict) else None


def _encode(tok, rec, max_len, with_reasoning, strip_call_text):
    msgs = [dict(m) for m in rec["messages"]]
    # Inkling's template states a thinking-effort level in every prompt. It must match the
    # sample: "none" when reasoning traces are left out, else the effort they were made with.
    effort = None if "reasoning_effort" not in INKLING_LIKE else \
        ((rec.get("reasoning_effort") or "medium") if (with_reasoning and rec.get("reasoning")) else "none")
    if strip_call_text:
        for m in msgs:
            if m["role"] == "assistant" and m.get("tool_calls"):
                m["content"] = ""
    tools = rec.get("tools")
    if with_reasoning and rec.get("reasoning"):
        traces = iter(rec["reasoning"])
        for m in msgs:
            if m["role"] == "assistant":
                r = next(traces, "")
                if r:
                    m["reasoning_content"] = r
    pieces, prev = [], ""
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        prefix = render(tok, msgs[:i], tools, True, effort)
        upto = render(tok, msgs[:i + 1], tools, False, effort)
        sw = TURN_END["swap"]
        if sw and upto.endswith(sw[0]) and any(x["role"] == "assistant" for x in msgs[i + 1:]):
            upto = upto[:-len(sw[0])] + sw[1]
        # GEN_PREFILL: text the generation prompt adds that a finished turn doesn't keep (Gemma 4
        # 26B's empty thought channel). The answer is trained after it, as the model sees it live.
        pf = GEN_PREFILL["text"]
        core = prefix[:-len(pf)] if pf and prefix.endswith(pf) else prefix
        if not core.startswith(prev) or not upto.startswith(core):
            return "unstable"
        pieces.append((prefix[len(prev):], False))
        pieces.append((upto[len(core):], True))
        prev = upto
    if not pieces:
        return None
    ids, labels = [], []
    for text, train in pieces:
        t = tok(text, add_special_tokens=False)["input_ids"]
        ids += t
        labels += t if train else [-100] * len(t)
    if len(ids) > max_len or not any(x != -100 for x in labels):
        return None
    return {"input_ids": ids, "labels": labels}


class TokenBudgetCollator:
    def __init__(self, pad_id):
        self.pad = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad)
        lab = torch.full((len(batch), n), -100)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            lab[i, :L] = torch.tensor(b["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


# --- Chunked loss (small GPUs) ----------------------------------------------------------------
def cap_gpu_memory(reserve_gb=16):
    """On an APU (Strix Halo: the GPU's memory is system RAM through GTT), keep this process reserve_gb under
    the GPU's limit. Filling it froze the whole Z13 twice (2026-12-06: the desktop blocked on GPU memory
    eviction); over the cap PyTorch raises out-of-memory in this job instead, which resumes from its
    checkpoint. Only on ROCm; NVIDIA GPUs report out-of-memory without freezing the machine."""
    if not torch.cuda.is_available() or not getattr(torch.version, "hip", None):
        return None
    total = torch.cuda.get_device_properties(0).total_memory
    frac = max(0.1, (total - reserve_gb * 2**30) / total)
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    print(f"[train] GPU memory capped at {frac * total / 2**30:.0f} of {total / 2**30:.0f} GiB "
          f"({reserve_gb} GiB kept free for the desktop)", flush=True)
    return frac * total


def chunked_lm_loss(model, inputs, labels, num_items_in_batch=None, chunk=None, offload_after=None):
    """Causal-LM loss without materializing the full [tokens x vocab] logits: the output layer and cross
    entropy run on `chunk` positions at a time and are recomputed in the backward pass. Same math as
    transformers' ForCausalLMLoss (shift, fp32 cross entropy, sum / num_items_in_batch or mean); at 16K tokens
    the full logits alone are 4 GB (LFM2.5) / 8 GB (LFM3) in fp32, more than an 8 GB GPU has (laptop, 2026-12-05).
    Output-layer modules that scale their own logits (Dory's DoryLMHead) are handled because the layer itself
    is called; final logit soft-capping is applied like each model does it (Gemma: in bf16; Inkling: its own
    module after the fp32 cast)."""
    from torch.utils.checkpoint import checkpoint
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    cfg = base.config.get_text_config()
    cap = getattr(cfg, "final_logit_softcapping", None)
    chunk = chunk or max(128, (32 << 20) // cfg.vocab_size)  # ~32M logits per chunk (128 MB in fp32)
    import contextlib
    long = offload_after is not None and inputs["input_ids"].size(1) > offload_after
    # long sequences only: keep the tensors saved for backward in pinned system RAM instead of on the GPU
    with torch.autograd.graph.save_on_cpu(pin_memory=True) if long else contextlib.nullcontext():
        h = base.model(**inputs).last_hidden_state
    shift = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:].to(h.device)

    own_cap = getattr(base, "logit_softcap", None)  # Inkling: fp32 first, then its own soft-cap module

    def part(hc, lc):
        logits = base.lm_head(hc)
        if own_cap is not None:
            logits = own_cap(logits.float())
        elif cap:  # Gemma: soft-capping in the model dtype, as its forward does
            logits = torch.tanh(logits / cap) * cap
        logits = logits.float()
        return torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), lc.reshape(-1),
                                                 ignore_index=-100, reduction="sum")

    total = sum(checkpoint(part, h[:, i:i + chunk], shift[:, i:i + chunk], use_reentrant=False)
                for i in range(0, h.size(1), chunk))
    if num_items_in_batch is None:
        return total / shift.ne(-100).sum().clamp(min=1)
    return total / (num_items_in_batch.to(total.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch)


def chunk_attention(model_module, chunk=1024):
    """Training-only memory fix for models whose attention must run "eager" (Inkling: per-token sinks and a
    learned position bias rule out the fused kernels). Eager attention keeps the full queries x keys score
    table (plus fp32 softmax copies) for every head: several GB per layer at 8K tokens. Each query's
    softmax only involves its own row, so computing the queries in slices gives the same result; each
    slice is recomputed in the backward pass, so only one slice's tables exist at a time. The model,
    its weights and its export are unchanged. Returns the number of patched modules (0 or 1)."""
    orig = getattr(model_module, "eager_attention_forward", None)
    if orig is None or getattr(orig, "_chunked", False):
        return 0
    from torch.utils.checkpoint import checkpoint

    def forward(module, query, key, value, attention_mask, scaling, dropout=0.0, position_bias=None,
                sinks=None, **kwargs):
        n = query.shape[2]
        if n <= chunk or not torch.is_grad_enabled():
            return orig(module, query, key, value, attention_mask, scaling, dropout=dropout,
                        position_bias=position_bias, sinks=sinks, **kwargs)

        def piece(q, m, pb, sk):
            return orig(module, q, key, value, m, scaling, dropout=dropout, position_bias=pb, sinks=sk,
                        **kwargs)[0]
        outs = []
        for s in range(0, n, chunk):
            cut = lambda t: t[:, :, s:s + chunk] if t is not None and t.dim() == 4 and t.shape[2] == n else t  # noqa: E731
            outs.append(checkpoint(piece, query[:, :, s:s + chunk], cut(attention_mask), cut(position_bias),
                                   cut(sinks), use_reentrant=False))
        return torch.cat(outs, dim=1), None  # outputs are [batch, queries, heads, dim]
    forward._chunked = True
    model_module.eager_attention_forward = forward
    return 1


def chunk_feed_forward(model, chunk=4096):
    """Run each layer's feed-forward block (position-wise, so the math is unchanged) on `chunk` positions at a
    time, each recomputed in backward: its wide intermediate activations then exist for one chunk at a time
    instead of the whole sequence. Dropout RNG is replayed by checkpoint, so recomputation is exact."""
    from torch.utils.checkpoint import checkpoint
    n = 0
    for name, mod in model.named_modules():
        if name.split(".")[-1] in ("feed_forward", "mlp") and ".layers." in name:
            orig = mod.forward

            def fwd(x, *args, _orig=orig, **kw):
                if not (torch.is_grad_enabled() and x.dim() == 3 and x.size(1) > chunk):
                    return _orig(x, *args, **kw)
                return torch.cat([checkpoint(_orig, x[:, i:i + chunk], *args, use_reentrant=False, **kw)
                                  for i in range(0, x.size(1), chunk)], dim=1)
            mod.forward = fwd
            n += 1
    return n


class ChunkedLossTrainer(Trainer):
    offload_after = None  # set from --offload-after
    loss_is_scaled_for_ga = True  # normalized by num_items_in_batch over the accumulated batch, like the model's own loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = dict(inputs)
        labels = inputs.pop("labels")
        loss = chunked_lm_loss(self.accelerator.unwrap_model(model), inputs, labels, num_items_in_batch,
                               offload_after=self.offload_after)
        if num_items_in_batch is None and model.training:  # a per-batch mean: scale for accumulation ourselves
            loss = loss / self.current_gradient_accumulation_steps
        return (loss, {"loss": loss}) if return_outputs else loss


# --- Resilience: graceful stop, timed checkpoints, battery guard, status file ----------------
STOP = {"requested": False, "why": None}


def _request_stop(signum, _frame):
    STOP.update(requested=True, why=signal.Signals(signum).name)
    print(f"[train] {STOP['why']} received: will checkpoint after this step and exit", flush=True)


def on_battery_low(threshold=25):
    try:
        ac = [Path(p).read_text().strip() for p in glob.glob("/sys/class/power_supply/AC*/online")]
        if any(v == "1" for v in ac):
            return False
        for bat in glob.glob("/sys/class/power_supply/BAT*"):
            status = Path(bat, "status").read_text().strip()
            cap = int(Path(bat, "capacity").read_text().strip())
            if status == "Discharging" and cap <= threshold:
                return True
    except (OSError, ValueError):
        pass
    return False


def battery_level():
    """Highest battery charge in percent, or None on machines without a battery."""
    caps = []
    for bat in glob.glob("/sys/class/power_supply/BAT*"):
        try:
            caps.append(int(Path(bat, "capacity").read_text().strip()))
        except (OSError, ValueError):
            pass
    return max(caps) if caps else None


def wait_for_power(out, resume_pct):
    """After a battery stop: wait (no GPU work, model unloaded at exec) until the battery is back to
    resume_pct, then return True so the caller restarts training from the checkpoint it just saved.
    Returns False if the job is stopped by hand while waiting (jobctl stop / SIGTERM)."""
    STOP.update(requested=False, why=None)
    st = out / "status.json"
    try:
        d = json.loads(st.read_text())
        d.update(phase="waiting for power", updated=time.strftime("%Y-%m-%d %H:%M:%S"))
        st.write_text(json.dumps(d, indent=1))
    except (OSError, ValueError):
        pass
    said = None
    while not STOP["requested"]:
        lvl = battery_level()
        if lvl is None or lvl >= resume_pct:
            print(f"[train] battery at {lvl}% (resume at {resume_pct}%): resuming from the checkpoint "
                  f"({time.strftime('%a %H:%M')})", flush=True)
            return True
        msg = f"[train] waiting for power: battery {lvl}%, resuming at {resume_pct}%"
        if msg != said:
            print(msg + f" ({time.strftime('%a %H:%M')})", flush=True)
            said = msg
        time.sleep(60)
    print("[train] stopped by hand while waiting for power", flush=True)
    return False


# Dory is a looped model whose loop count can be set at inference (1-4; NVIDIA's default 2). Loop-aware
# training (user 2026-12-05): each optimizer step runs a random loop count, weighted toward 2, so the
# fine-tune works at every setting. Evaluation and the saved config stay at 2 loops.
DORY_LOOPS = {1: 0.15, 2: 0.5, 3: 0.15, 4: 0.2}


class LoopSampler(TrainerCallback):
    def __init__(self, model, seed):
        self.cfgs = {id(c): c for c in (model.config, getattr(model.get_base_model(), "config", model.config))}
        self.seed = seed

    def _set(self, n):
        for c in self.cfgs.values():
            c.n_recurrent_loops = n

    def on_step_begin(self, args, state, control, **kw):
        rng = random.Random(self.seed * 1_000_003 + state.global_step)  # same draw after a resume
        self._set(rng.choices(list(DORY_LOOPS), weights=list(DORY_LOOPS.values()))[0])

    def on_step_end(self, args, state, control, **kw):
        self._set(2)  # evaluation and checkpoints see the default


class TimeBox(TrainerCallback):
    """Cap training at --max-hours of training time, counted across stops and resumes
    (Inkling v0.1: 8 h, user 2026-12-05). After a few steps it measures the real time per step; if the
    planned run won't fit, it shortens the cosine schedule so the learning rate still decays to zero at
    the new last step, then ends training there normally (adapter saved, DONE written). The fitted
    length is kept in timebox.json so a resumed run keeps the same schedule."""

    def __init__(self, out, hours, calib_steps=6):
        self.f, self.budget, self.calib = out / "timebox.json", hours * 3600, calib_steps
        self.d = json.loads(self.f.read_text()) if self.f.exists() else {"elapsed_s": 0.0, "fit_steps": None}
        self.d["budget_h"] = hours

    def _apply(self, sched, steps):
        import functools
        for i, fn in enumerate(sched.lr_lambdas):
            if isinstance(fn, functools.partial) and "num_training_steps" in fn.keywords:
                sched.lr_lambdas[i] = functools.partial(fn.func, *fn.args, **{**fn.keywords, "num_training_steps": steps})

    def on_train_begin(self, args, state, control, lr_scheduler=None, **kw):
        self.t, self.step0, self.t_session = time.time(), state.global_step, time.time()
        if self.d["fit_steps"] and lr_scheduler is not None:
            self._apply(lr_scheduler, self.d["fit_steps"])
            print(f"[train] time box: schedule kept at {self.d['fit_steps']} steps "
                  f"({self.d['elapsed_s'] / 3600:.2f} of {self.budget / 3600:.0f} h used)", flush=True)

    def on_step_end(self, args, state, control, lr_scheduler=None, **kw):
        now = time.time()
        self.d["elapsed_s"] += now - self.t
        self.t = now
        done_here = state.global_step - self.step0
        if self.d["fit_steps"] is None and done_here >= self.calib:
            per_step = (now - self.t_session) / done_here
            left = state.max_steps - state.global_step
            if self.d["elapsed_s"] + left * per_step > self.budget:
                fit = state.global_step + int((self.budget - self.d["elapsed_s"]) / per_step * 0.97)
                fit = max(state.global_step + 1, min(fit, state.max_steps))
                self.d["fit_steps"] = fit
                if lr_scheduler is not None:
                    self._apply(lr_scheduler, fit)
                print(f"[train] time box: {per_step:.0f} s/step, {state.max_steps} steps won't fit in "
                      f"{self.budget / 3600:.0f} h; schedule shortened to {fit} steps", flush=True)
            else:
                self.d["fit_steps"] = state.max_steps
        if (self.d["fit_steps"] and state.global_step >= self.d["fit_steps"]) or self.d["elapsed_s"] >= self.budget:
            print(f"[train] time box reached at step {state.global_step} "
                  f"({self.d['elapsed_s'] / 3600:.2f} h): finishing", flush=True)
            control.should_save = True
            control.should_training_stop = True
        self.f.write_text(json.dumps(self.d, indent=1))
        return control


class Resilience(TrainerCallback):
    def __init__(self, out, ckpt_minutes, battery_pct):
        self.out, self.every, self.battery_pct = out, ckpt_minutes * 60, battery_pct
        self.last_save = time.time()
        self.t0 = time.time()

    def _status(self, state, phase):
        done = state.global_step / max(1, state.max_steps)
        el = time.time() - self.t0
        last = next((h for h in reversed(state.log_history) if "loss" in h), {})
        (self.out / "status.json").write_text(json.dumps({
            "phase": phase, "step": state.global_step, "max_steps": state.max_steps,
            "progress": round(done, 4), "epoch": round(state.epoch or 0, 3),
            "loss": last.get("loss"), "eval_loss": next((h["eval_loss"] for h in reversed(
                state.log_history) if "eval_loss" in h), None),
            "elapsed_h": round(el / 3600, 2), "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stop_reason": STOP["why"]}, indent=1))

    def on_step_end(self, args, state, control, **kw):
        if on_battery_low(self.battery_pct) and not STOP["requested"]:
            STOP.update(requested=True, why="battery_low")
            print("[train] on battery below threshold: checkpointing and stopping", flush=True)
        if time.time() - self.last_save > self.every:
            control.should_save = True
        if STOP["requested"]:
            control.should_save = True
            control.should_training_stop = True
        if state.global_step % 5 == 0:
            self._status(state, "stopping" if STOP["requested"] else "training")
        return control

    def on_log(self, args, state, control, logs=None, **kw):
        """Full metric history for the dashboard: one JSON line per log/eval event."""
        if not logs:
            return
        now = time.time()
        rec = {"t": round(now, 1), "step": state.global_step, "epoch": round(state.epoch or 0, 4),
               **{k: v for k, v in logs.items() if isinstance(v, (int, float))}}
        # throughput since the previous log line (tokens actually trained on, from the trainer)
        ntok = state.num_input_tokens_seen or 0
        if getattr(self, "_last", None) and ntok:
            dt = now - self._last[0]
            if dt > 0:
                rec["tokens_per_s"] = round((ntok - self._last[1]) / dt, 1)
        self._last = (now, ntok)
        with open(self.out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    def on_save(self, args, state, control, **kw):
        self.last_save = time.time()
        self._status(state, "stopping" if STOP["requested"] else "training")


def latest_checkpoint(out):
    ckpts = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return str(ckpts[-1]) if ckpts else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=CFG, required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests")
    ap.add_argument("--limit", type=int, default=None, help="use only N examples")
    ap.add_argument("--with-reasoning", action="store_true", help="inkling: train on teacher traces")
    ap.add_argument("--resume", action="store_true", help="(default) resume from latest checkpoint")
    ap.add_argument("--fresh", action="store_true", help="ignore existing checkpoints")
    ap.add_argument("--gpu-reserve-gb", type=float, default=16,
                    help="ROCm APUs: keep this much GPU memory free (a full GTT froze the machine)")
    ap.add_argument("--ckpt-minutes", type=int, default=30, help="also checkpoint this often")
    ap.add_argument("--battery-pct", type=int, default=25, help="stop if on battery at/below this")
    ap.add_argument("--battery-resume-pct", type=int, default=50,
                    help="after a battery stop, resume automatically once the battery is back to this")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample-frac", type=float, default=1.0,
                    help="train on a seeded random fraction of the training examples (v0.1: 0.25)")
    ap.add_argument("--epochs", type=float, default=None, help="override CFG epochs (v0.1: 1)")
    ap.add_argument("--eval-n", type=int, default=60, help="held-out examples for eval loss")
    ap.add_argument("--chunked-loss", action="store_true",
                    help="compute the loss and feed-forward blocks in chunks (same math, far less GPU memory at long "
                         "lengths; any causal LM with a plain or self-scaling output layer, Gemma soft-capping included)")
    ap.add_argument("--attn-chunk", type=int, default=0,
                    help="with --chunked-loss: run eager attention in slices of this many queries (0: off)")
    ap.add_argument("--ff-chunk", type=int, default=4096,
                    help="with --chunked-loss: positions per feed-forward chunk (smaller = less GPU memory, same math)")
    ap.add_argument("--offload-after", type=int, default=None,
                    help="with --chunked-loss: sequences longer than this keep backward tensors in system RAM")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="time box: at most this many hours of training (counted across resumes); the cosine "
                         "schedule is shortened to fit, so it still ends at zero")
    ap.add_argument("--evals", type=int, default=4, help="eval (and checkpoint) this many times")
    a = ap.parse_args()
    c = CFG[a.model]
    TEMPLATE_KW.update(c.get("template_kwargs", {}))
    GEN_PREFILL["text"] = c.get("gen_prefill", "")
    TURN_END["swap"] = c.get("turn_end")
    if a.model == "inkling":
        INKLING_LIKE.add("reasoning_effort")
    data = Path(a.data or ROOT / f"data/sft/{a.model}.jsonl")
    out = Path(a.out or ROOT / f"runs/{a.model}-sft")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists() and not a.fresh:
        print(f"[train] {out} already finished (DONE); use --fresh to retrain")
        return

    cap_gpu_memory(a.gpu_reserve_gb)
    tok = AutoTokenizer.from_pretrained(c["base"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # Tokenize (cached per data file + settings).
    cache = out / f"tokens-{data.stem}-{int(a.with_reasoning)}-{c['max_len']}.pt"
    if cache.exists() and cache.stat().st_mtime > data.stat().st_mtime:
        examples = torch.load(cache)
    else:
        t, examples, skipped, stats = time.time(), [], 0, {}
        with data.open() as f:
            for n, line in enumerate(f):
                if a.limit and n >= a.limit:
                    break
                e = encode(tok, json.loads(line), c["max_len"], a.with_reasoning, stats)
                if e is None:
                    skipped += 1
                else:
                    examples.append(e)
        torch.save(examples, cache)
        print(f"tokenized {len(examples)} examples ({skipped} skipped, {stats}) in {time.time() - t:.0f}s")
    random.Random(a.seed).shuffle(examples)
    n_eval = min(a.eval_n, len(examples) // 10)
    eval_set, train_set = examples[:n_eval], examples[n_eval:]
    if a.sample_frac < 1:
        train_set = train_set[:max(1, round(len(train_set) * a.sample_frac))]  # already shuffled (seeded)
    n_tok = sum(len(e["input_ids"]) for e in train_set)
    print(f"train {len(train_set)} ({n_tok / 1e6:.1f}M tokens), eval {len(eval_set)}")

    model = c["loader"].from_pretrained(c["base"], dtype=torch.bfloat16, device_map={"": 0})
    model.config.use_cache = False
    lora = LoraConfig(r=c["r"], lora_alpha=c["alpha"], lora_dropout=0.05, target_modules=c["targets"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # Batch by token budget: per-device batch 1, accumulate to ~batch_tokens per step.
    avg_len = n_tok / max(1, len(train_set))
    accum = max(1, round(c["batch_tokens"] / avg_len))
    steps_per_epoch = math.ceil(len(train_set) / accum)
    total_steps = max(1, math.ceil(steps_per_epoch * (a.epochs or c["epochs"])))
    args = TrainingArguments(
        output_dir=str(out), per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=accum, num_train_epochs=a.epochs or c["epochs"], max_steps=a.max_steps,
        learning_rate=c["lr"], lr_scheduler_type="cosine", warmup_steps=0.03,  # < 1 = fraction of steps (transformers 5)
        weight_decay=0.0,
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5, eval_strategy="steps", eval_steps=max(10, total_steps // a.evals),
        save_strategy="steps", save_steps=max(10, total_steps // a.evals), save_total_limit=3,
        # plain random order: with one conversation per step, length grouping saves no padding and
        # its long-to-short sweeps (blocks of ~50 steps) made the loss curve a sawtooth
        report_to="none",
        include_num_input_tokens_seen=True,
        dataloader_num_workers=0,  # workers die on a job stop (SIGTERM to the whole unit) before the stop checkpoint
         remove_unused_columns=False, seed=a.seed)
    print(f"accumulation {accum} (~{accum * avg_len:.0f} tokens/step), {steps_per_epoch} steps/epoch")
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, _request_stop)
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    if gpu_gb < 16 and a.model in ("lfm25", "lfm3") and not a.chunked_loss:
        # small GPU (the 8 GB laptop): same math, chunked so 16K-token examples fit (verified 2026-12-05)
        a.chunked_loss, a.offload_after = True, a.offload_after or 8192
        print(f"[train] {gpu_gb:.1f} GB GPU: using --chunked-loss --offload-after {a.offload_after}", flush=True)
    # Out-of-memory step-down (unattended runs, 2026-12-06): every GPU out-of-memory error is counted in
    # oom_level, and each restart uses a smaller footprint with the same math. Level 1: half-size feed-forward
    # chunks (GPU memory only); 2: quarter-size and offload from 1024 tokens; 3+: eighth-size, offload from 512.
    # Smaller chunks come first because offloading moves memory into system RAM, the tighter side on an APU.
    oom_file = out / "oom_level"
    level = int(oom_file.read_text()) if oom_file.exists() else 0
    if level and a.chunked_loss:
        a.ff_chunk = max(128, a.ff_chunk >> min(level, 3))
        # big shared-memory GPUs (APU / GB10): "offloading" stays in the same RAM, outside the GPU cap, and
        # can fill it (Inkling on the Z13 went into swap at 0 GB free); smaller chunks only there
        if level >= 2 and gpu_gb < 64:
            a.offload_after = min(a.offload_after or 8192, 1024 if level == 2 else 512)
        print(f"[train] out-of-memory step-down level {level}: feed-forward chunks of {a.ff_chunk}, "
              f"offload from {a.offload_after} tokens", flush=True)
    ChunkedLossTrainer.offload_after = a.offload_after
    if a.chunked_loss:
        print(f"[train] chunked loss; feed-forward chunked in {chunk_feed_forward(model, chunk=a.ff_chunk)} layers", flush=True)
        if a.attn_chunk:
            if chunk_attention(sys.modules[type(model.get_base_model()).__module__], a.attn_chunk):
                print(f"[train] eager attention computed in slices of {a.attn_chunk} queries", flush=True)
    trainer = (ChunkedLossTrainer if a.chunked_loss else Trainer)(model=model, args=args, train_dataset=train_set, eval_dataset=eval_set,
                      data_collator=TokenBudgetCollator(tok.pad_token_id),
                      callbacks=[Resilience(out, a.ckpt_minutes, a.battery_pct)]
                      + ([LoopSampler(model, a.seed)] if a.model == "dory" else [])
                      + ([TimeBox(out, a.max_hours)] if a.max_hours else []))
    resume = None if a.fresh else latest_checkpoint(out)
    if not resume:  # a fresh run starts a fresh curve (the dashboard plots metrics.jsonl)
        (out / "metrics.jsonl").unlink(missing_ok=True)
    print(f"[train] {'resuming from ' + resume if resume else 'starting fresh'}", flush=True)
    try:
        trainer.train(resume_from_checkpoint=resume)
    except torch.OutOfMemoryError:
        oom_file.write_text(str(level + 1))
        print(f"[train] GPU out of memory at step {trainer.state.global_step}: restarting from the last checkpoint "
              f"at step-down level {level + 1}", flush=True)
        raise
    if STOP["requested"]:
        print(f"[train] stopped cleanly ({STOP['why']}) at step {trainer.state.global_step}; "
              f"restart the same command to resume", flush=True)
        (out / "STOPPED").write_text(STOP["why"] or "")
        if STOP["why"] == "battery_low" and wait_for_power(out, a.battery_resume_pct):
            (out / "STOPPED").unlink(missing_ok=True)
            sys.stdout.flush()
            os.execv(sys.executable, [sys.executable] + sys.argv)  # fresh process: resumes the checkpoint
        return
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    Path(out / "STOPPED").unlink(missing_ok=True)
    print(f"saved adapter to {out / 'adapter'}; peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
