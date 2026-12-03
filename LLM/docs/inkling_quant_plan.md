# Inkling 2 Mini quantization plan (Flipper One, 16 GB)

Goal: best quality per byte for Inkling 2 Mini running CPU-only (llama.cpp) on the 16 GB
Flipper One, with 64K context. Everything is measured, nothing adopted on theory alone.

## Budget (measured 2026-11-30)

| Item | GB |
|---|---|
| RAM the Inkling process may use (16 GB − ~1 GB OS under load − ~1 GB tool headroom) | ~14.0 |
| Non-weight overhead at 64K, KV K=q8_0 / V=q4_0 (peak 13.22 − 11.65 file) | 1.57 |
| **Weight budget** | **≤ 12.4 → target 12.3** |
| Unsloth UD-IQ3_XXS (reference point) | 11.65 |

Flipper OS Basic profile: ~190 MB idle, ~400 MB heavy router + tshark (Kickstarter update #2).

## What the model is made of (from the GGUFs)

26.07B params, 128 experts / 8 active, 24 blocks, **blocks 6-17 run 3x per token** (loop),
vocab 200,058.

| Group | Lossless (Q8_K_XL) | Unsloth IQ3_XXS |
|---|---|---|
| ffn_gate_up_exps (16.3B) | 13.08 GB, NVFP4 (+4 layers BF16) | 5.71 GB, 2.80 bpw: IQ3_XXS ×13 layers, IQ2_S/XS/XXS ×11 |
| ffn_down_exps (8.2B) | 6.54 GB | **4.59 GB, 4.50 bpw: kept NVFP4** (IQ4_NL layers 20-23) |
| output (0.46B) | BF16 | Q5_K 0.32 GB |
| token_embd (0.46B) | BF16 | Q4_K 0.26 GB |
| attention q/k/v/o/gate/rel (0.6B) | BF16 | ~Q8_0/Q6_K 0.6 GB |
| router ffn_gate_inp, loop controllers | F32 | F32 (tiny) |

Q8_K_XL keeps all experts in their released NVFP4 and the rest BF16: it is effectively
lossless and serves as both the requantization source and the KLD reference.

## Levers, in expected order of value

1. **Rebalance down vs gate_up.** Down experts sit at 4.5 bpw (39% of the file) while
   gate_up is squeezed to 2.8. Try down at IQ4_XS / IQ3_S with gate_up raised.
2. **Loop-aware allocation.** Blocks 6-17 execute 3x, so their error compounds; Unsloth puts
   2-bit gate_up in blocks 6, 7, 8, 12. Give the loop more bits, the outer blocks fewer.
3. **In-domain importance matrix** (Flipper conversations, tool schemas, shell output,
   security text) instead of generic text; it also yields per-expert usage counts.
4. **Spend the extra 0.65 GB** (12.3 vs 11.65) where KLD says it matters most.
5. **Expert pruning** (REAP-style): drop the least-used experts per layer by in-domain usage
   (router rows + expert slices removed in the original checkpoint before conversion), then
   spend the saved bytes on higher precision for the remaining experts. Highest potential,
   highest risk (out-of-domain prompts); only adopted if eval holds.
6. Small stuff: token_embd is a lookup (try IQ4_XS/Q3_K), keep output ≥ Q5_K, keep
   attention ≥ Q6_K (it carries the LoRA fine-tune), routers/controllers stay F32.
7. llama.cpp's own allocator (`--target-size 12.3G --imatrix`) as an automatic baseline and
   as a starting point for the loop-aware variants.

## Candidates

| ID | Recipe |
|---|---|
| A | Unsloth UD-IQ3_XXS (as downloaded) |
| B | llama.cpp `--target-size 12.3G` with in-domain imatrix |
| C | B + loop blocks 6-17 forced ≥ IQ3_XXS gate_up / ≥ IQ4_XS down |
| D | Rebalanced manual: gate_up IQ3_S (loop) / IQ3_XXS (outer), down IQ4_XS, attn Q6_K |
| E | Best of B-D after pruning the least-used experts (e.g. 128 → 112 / 96) |

## Measurements per candidate

* Size (must be ≤ 12.3 GB) and peak RSS at 64K (`scripts/measure_mem.sh`).
* **KL divergence vs Q8_K_XL** on a held-out in-domain text (`llama-perplexity
  --kl-divergence`): mean KLD, 99th-percentile KLD, top-1 token agreement.
* Eval harness: tool rounds (action, tool match, schema) + KaliBench, against the same
  endpoint settings as the device.
* Long-context check for the KV choice (q8/q4 vs q4/q4): retrieval of facts 30K+ tokens back.
* CPU speed (Z13 now; **ARM speed needs an RK3576 board**: IQ2/IQ3 kernels are slower than
  K-quants on cores without dot-product instructions such as the Cortex-A72).

## Order of work

1. Build in-domain calibration text + disjoint KLD text (`scripts/make_calib.py`).
2. imatrix on Q8_K_XL with the calibration text (also gives expert usage).
3. Candidates A-D, measure; pick the best recipe.
4. Pruning study (E) if A-D leave quality on the table.
5. Re-run the chosen recipe on the **fine-tuned** model (imatrix from the fine-tuned model).
