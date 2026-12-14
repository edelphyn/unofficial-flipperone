# Delphyn v0.2: plan

Status: in progress (2026-12-10): sources, packs (with fine-tuned EmbeddingGemma vectors), the checked teacher
questions and the lab command outputs are done; the teacher comparison is on its last model; the first training
data (grounded RAG answers) is written and being checked. 16 models planned, one long-context Indian per tier.
Nothing has been trained yet.

Companion documents in this folder:

| File | What it covers |
|---|---|
| `PLAN.md` | scope, what changes from v0.1, machines, order of work, open decisions (this file) |
| `RAG.md` | how retrieval works without tool calls, the knowledge packs, training and testing for RAG |
| `SECURITY_DB.md` | phishing, spam and malware identification; the on-device hash and IOC database |
| `LOG_ANALYSIS.md` | analyzing logs and radio data: a new chat per log, chunking with running summaries |
| `CODING.md` | what the models learn about C, Rust, the FlipCTL stack, LLM runtimes, networking and ROS |
| `DATASETS.md` | every dataset and document source, its license, and whether it is open and free |

## 1. Scope (from the user's plan, 2026-12-09)

1. **Start over.** v0.1 pieces are reused only where they help (listed per document). No v0.1 training mix is
   carried over as is.
2. **No tool calling.** No tools in the chat template, no tool-call training examples, and no `escalate`: each
   model runs on its own. The one exception is retrieval (RAG), which the **runtime** does before the model
   answers, so the model never emits a call (see `RAG.md`).
3. **"do" and "teach" modes stay**, both without tools:
   - *do* (default): short, direct answers. Where an action is needed, the model gives the exact command or
     code for the user to run, and how to read the result. It never claims to have run anything.
   - *teach*: the same content, explained step by step (what, why, how to read the output, how to do it
     yourself), until the user turns it off.
   - Switching works as in v0.1: by a cue in the chat ("teach me", "explain as you go"; "just do it",
     "quiet mode"). A UI toggle may insert the cue. Later, *do* gains tools; *teach* stays tool-free.
4. **Works with a RAG** (`RAG.md`).
5. **Documentation**: these files, plus a user guide and a developer guide shipped with the release.
6. **Phishing, spam and malware identification**, with a malware-hash database downloaded to the Flipper
   (`SECURITY_DB.md`).
7. **Coding**: C for general Linux work; every relevant Flipper One component (FlipCTL and its plugins,
   on-device LLMs such as these, drivers and services); popular libraries; plus networking and ROS
   (`CODING.md`).
8. **Basic Linux and security commands** (user, 2026-12-09): everyday shell work (files, permissions, processes,
   services, logs, packages, networking: `ls`, `find`, `grep`, `chmod`, `ps`, `systemctl`, `journalctl`, `apt`,
   `ip`, `ss`, `ssh`, `curl`...) and common security tools (`nmap`, `tcpdump`, `tshark`, `ncat`, `openssl`, `gpg`,
   `iptables`/`nftables`/`ufw`, `fail2ban`, `hashcat`, `john`, `hydra`, `aircrack-ng`, `lynis`, `clamav`...).
   The model gives the exact command with the right flags, explains how to read the output (teach mode: why each
   flag), and warns before anything destructive. Scans, captures and password attacks are framed for the user's
   own devices and networks or ones they are authorized to test; the model asks when the target is unclear and
   declines to target others. Training examples use real output from the lab containers (an isolated lab network
   for scans), and the knowledge packs carry the man pages and tldr pages of these tools.
9. **Analyzing data the Flipper One sees**: logs, radio data and more. Each log starts a new chat; if it does
   not fit, it is analyzed in chunks, each using the summary of the chunks before (`LOG_ANALYSIS.md`).

Rockchip (RKLLM/NPU) builds are out of v0.2 until the user adds them back; one may be built only to test
something.

## 2. What changes from v0.1

| Area | v0.1 | v0.2 |
|---|---|---|
| Tools | 14 tools + `escalate`, runtime confirms risky ones | none; the runtime injects retrieved context |
| Model tiers | default model + escalation model per RAM tier | each model independent; one per tier/target |
| Knowledge | `knowledge` tool the model chose to call | retrieval on every turn, by the runtime |
| Data | tool trajectories (simulated tool results) | answers, explanations, code, analysis; grounded Q&A over the knowledge packs |
| Security | general security knowledge | phishing/spam/malware triage + hash and IOC lookup |
| Logs | single-shot | new chat per log, chunked with running summaries |
| NPU builds | yes | no (unless needed for a test) |

v0.1 parts worth reusing (each checked before use, none required):
- the knowledge-base builder (`build_knowledge.py`, SQLite FTS5) and its sources (man, tldr, Flipper Zero
  and Flipper One docs, CVE, ham, ROS, language docs) as the starting corpus;
- the ham question pools and Part 97 parser (public domain);
- the do/teach mechanism (cue detection, style rules) and the teach-variant generator, minus tool calls;
- the training scripts (MLX on the Mac/Spark, PEFT on the Framework), the release scripts, cards and the
  eval harness (its non-tool parts);
- the lab containers (real Debian userland) for executing and checking code and producing real logs.
- **Not reused:** tool-call trajectories, the escalate data, and the ~12 v0.1 examples that probed
  networks the user didn't own (found in the Pacific review; dropped from anything reused).

## 3. Models

Base models are chosen once the data plan is agreed (separate proposal). Rules carried over: no Chinese
models, and no training data generated by Chinese models; no Claude outputs as training data. Teacher for
generated data: **gpt-oss-120b** (OpenAI, Apache-2.0) on the Spark; **Laguna S 2.1** (Poolside) as the
independent checker/judge on the Mac once v0.1 is done (no model grades its own output).

The teacher and the checker are now picked per task by the teacher comparison (`TEACHER_COMPARISON.md`,
9 open models), replacing the gpt-oss / Laguna split above once its results are in.

**Embedder (user, 2026-12-10: "do whatever gives the best result"): EmbeddingGemma 300M fine-tuned on the
train split's teacher questions + realistic queries** (`embed_finetune.py --data both`, saved as
`data/v02/emb-ft/gemma-300m-both`), vectors stored as int8 (no measurable loss). On the 972 held-out realistic
queries: recall@1 0.19 -> 0.24, recall@5 0.38 -> 0.47 against stock (`EMBEDDER_BENCH.md`). The first fine-tune
(teacher questions only) did not help on realistic queries; adding ~2,600 realistic training queries did. The
fine-tuned model ships with the packs; as a Gemma derivative it keeps Google's Gemma terms. Stock EmbeddingGemma
stays the deduplication embedder.

## Training length (user, 2026-12-09)

All 16 v0.2 models (the 13 Delphyn models and the three Ultras) train their **full schedule**, like
the long v0.1 runs: no time box on any model. `train_sft.py` and `train_ultra.py` still accept `--max-hours`,
but no v0.2 job passes it, and the Ultras' 2-hour cap from v0.1 is gone.

**Long-context Indian models (user, 2026-12-10).** Every tier has one long-context option named Indian, within
the 16 models and at most 5 per tier. It gets extra long-document training (`scripts/v02/gen_longdoc_data.py`:
whole documents up to 256K tokens with the answer anywhere, long logs with known facts, summaries of whole
documents) and ships with the longest context that fits the device. Picks, measured with
`scripts/v02/mem_probe.py` (CPU, a full search result in the prompt; budgets for the model process: 4 GB device
~2.1 GB, 8 GB ~5.3 GB, 16 GB ~13 GB):

| Tier | Indian | Context | Measured peak |
|---|---|---|---|
| 4 GB | LFM3 1.7B (was Nano Atlantic in v0.1) | 128K (4-bit cache); 256K needs 2.24 GB | 1.78 GB |
| 8 GB | Gemma 4 E2B, Q4_K_M (was Micro Atlantic in v0.1) | 128K, its trained maximum (q8 cache) | 4.13 GB |
| 16 GB | Gemma 4 26B A4B (was Mini Arctic in v0.1) | 128K (4-bit cache) | 12.67 GB |
| 80 GB | Mistral Small 4 (unchanged) | trained to 1M; compressed (MLA) cache | - |

**Only the Indian models get the long-document training (user, 2026-12-11).** The other models keep the
standard data. Later, when tool calling comes back, escalation splits in two (user's plan): "think" goes to the
smarter models, and a new "long parse" route sends long inputs (a long log or command output, a stack trace,
another model's output) to the tier's Indian model, which extracts the information for them.

gpt-oss-20b, added the same day as a 16 GB option, is **Delphyn Mini Arctic** in v0.2 (32K fits, 12.78 GB;
64K does not). It is the same family as the main teacher, so no gpt-oss model checks or judges it. v0.1 repos
whose name moved were renamed `-deprecated` on Hugging Face (nano-atlantic, micro-atlantic, mini-arctic).
Not picked for 8 GB: Gemma 4 E4B reads its whole 5 GB file even when mapped (7.9 GB at 32K, over the budget;
it stays Micro Arctic as in v0.1), and Dory 1.0 4B uses 4.8 GB already at 64K (its looped layers keep more cache).

**Dory leaves the 4 GB tier (user, 2026-12-11).** Device benchmarks (Pi 4 under a Flipper One load, Pi 5,
Pocket Reform; public page) showed Nano Antarctic (Dory 1.0 4B) over the 2.1 GB budget and far too slow: 1.0
tokens/s on the Pi 4 and an estimated ~69 minutes to the first app answer on a Flipper One. v0.2 has no Nano
Antarctic (15 models); Dory stays as Micro Antarctic. The v0.1 release keeps its name.

**App changes from the benchmarks (v0.2).** The first app request (system prompt plus all 25 tool definitions,
~3,000 tokens) takes an estimated 3-6 minutes on a 4 GB Flipper One; follow-ups reuse the cache and start in seconds.
1. Saved prompt state: process the fixed prompt and tools once per model (install or first start), save
   llama-server's slot state (`--slot-save-path`, `/slots/0?action=save`) and restore it at each chat start.
2. Keep the server warm between messages (`cache_prompt`), so follow-ups only read the new text.
3. 4 GB tier: send only the tools the request can need, to shorten the first prompt.
4. Load models memory-mapped (no `--mlock`/`--no-mmap`), so Gemma 4's per-layer embeddings stay on storage.
5. Run llama.cpp with 4 threads pinned to the Cortex-A72 cores.

**Flung 8B: tested, kept out (user, 2026-12-11).** Graded by gpt-oss-120b and Laguna like the other models, its
answers are close to the large models' (teaching correct 4.93/5, grounded answers 4.58/5), but on a CPU it writes
1.1-1.7 tokens/s even on long answers, 7-8x slower than Granite 4.2 8B (under 0.5 tokens/s estimated on a Flipper One).

**Teacher comparison: three judges (user, 2026-12-11).** gpt-oss-120b, Laguna S 2.1 and Inkling 2 Small; Mistral
Large 3 and Ergo were dropped (about 30 more hours on the Mac alone).

**Nano Arctic fits (2026-12-11).** Working memory 1.77 GB under the 4 GB load (Pi 5, 16 KB pages: an upper bound);
the other 3.4 GB of its peak is the memory-mapped model file (mostly Gemma's per-layer tables), which the kernel
re-reads from storage as needed. Writing speed did not drop under the load.

**Order (user, 2026-12-10): smallest to largest.** The 4 GB tier trains first, then the 8 GB tier, then the
16 GB tier, then the Ultras (80 GB). The training jobs go into the cluster queue in that order, and a tier's jobs
may only start once every job of the smaller tiers has started. That way a free machine never sits idle, and
no larger model starts ahead of a smaller one.

## 4. Machines (user rules, 2026-12-09)

- **v0.1 finishes on the Mac Studio only.** Remaining: Delphyn Ultra Atlantic (Laguna S 2.1), then Delphyn
  Ultra Indian (Mistral Small 4); both pinned to the Mac, strict 2 h training cap each.
- **v0.2 uses the fastest machine for each task**, the Mac only after v0.1 is done:
  - Spark (GB10, 128 GB): teacher generation (gpt-oss-120b), training mid-size models, judging.
  - Framework (RTX 5070): embedding the knowledge packs, small-model training and evals.
  - Z13 (CPU): downloads, corpus parsing, indexing, deduplication, lab containers.
  - Mac Studio (after v0.1): the largest models, second teacher/judge.
  - Tiiny Pocket Lab (2026-12-10, on the Mac's USB): an extra model server (gpt-oss-120b) for data generation;
    a separate machine in the cluster queue, only for jobs written for it.
- One heavy GPU/RAM job per machine; the Spark runs with the memory guard and watchdog.
- v0.2 work lives in `~/flipper-one-v02` (its own copy of the project, own runs/logs, local git), so nothing
  touches the v0.1 release while it finishes.

## 5. Order of work

1. Agree on this plan and the dataset list (`DATASETS.md`), including the sources marked "ask" or "verify".
2. Download and license-check every source; record each source's license and URL in the pack metadata.
3. Build the knowledge packs (`RAG.md` §4) and the security database (`SECURITY_DB.md` §3); measure size
   per RAM tier.
4. Choose base models; set the context budget per tier (retrieved context + log chunks must fit).
5. Generate and check the training data (per area, in the lab where code or logs are involved).
6. Train, evaluate (held-out sets only; the eval-only datasets stay eval-only), iterate.
7. Release: GGUF files, knowledge packs, security DB, docs, cards.

### After the teacher comparison (proposed 2026-12-09)

Early start (user, 2026-12-10): the Spark starts generating while the Mac models finish, with the current leader
per task. First: grounded RAG answers by gpt-oss-120b (medium), `scripts/v02/gen_rag_answers.py`. A task is
redone with another teacher if the final comparison picks one.

1. Pick the teacher and the checker per task from the comparison (no model checks its own family's output).
2. Check the ~6,000 teacher questions with that checker (`v02-qcheck`); drop the failures.
3. Re-embed the knowledge packs with the fine-tuned EmbeddingGemma (done 2026-12-10), privacy scan,
   upload the packs to the public Hugging Face dataset.
4. Generate the training data per area with the chosen teachers: grounded RAG answers (do and teach) and
   "not in the sources" answers; code (C, Rust, Python), run and tested in the lab containers; log analysis
   (single and chunked); phishing/spam triage; ham radio; Linux and security commands (run in the lab for real
   output); casual chat. Technical answers follow `STYLE.md`.
   Every example passes the checker, the style checks and deduplication.
5. Security database once the abuse.ch key arrives (`SECURITY_DB.md`).
6. Confirm the 16 base models and each tier's context budget; download what is missing.
7. Train all 16 (25% sample, 1 epoch, full schedule, no time box), smallest tier first (4 GB, 8 GB, 16 GB, then
   Ultra 80 GB), each on the fastest free machine.
8. Evaluate each against its base on the held-out sets and the eval-only sets; then GGUF, cards, release.

### End of v0.2: NPU and diffusion experiments (user, 2026-12-11)

After the v0.2 models are trained and released. The MNT Pocket Reform (RK3588) may be used as the NPU test board
(user: its NPU is close enough to the Flipper One's RK3576 to start testing).
1. **Driver first.** The Reform runs MNT's mainline kernel: the NPU's device-tree nodes are disabled and no NPU
   driver is built. rk-llama.cpp (github.com/Mojo24x7/rk-llama.cpp, MIT) needs Rockchip's vendor RKNPU driver;
   the mainline driver (rocket) serves Mesa's TFLite delegate, not llama.cpp. Find a way that does not risk the
   Reform's boot (ask the user before any kernel or device-tree change).
2. **NPU llama.cpp test.** The 4 GB models as Q8_0 and Q4_0 (the NPU formats): first-answer time (prompt reading is
   where the NPU helps), writing speed and answer quality (perplexity, a few app requests) against the CPU.
3. **Diffusion test, no training.** Run a block-diffusion model's refinement passes on the NPU (Flung or similar,
   test only). On the CPU these cost Flung 7-8x in speed; on the NPU they look like batched prompt reading.
4. **Only if 3 is fast:** convert a 4B model whose license and training data meet the rules (for example Gemma 4
   E4B or Granite) to block diffusion with continued training (days of Spark time per attempt; needs training
   code and llama.cpp support of our own), then fine-tune it on the v0.2 data. Training a 4B model from scratch
   is out of reach (over a year of Spark time).

## 6. Decisions (user, 2026-12-09)

1. rkllm-granite: **stopped** (no Rockchip builds); rkllm-gemma cancelled too.
2. **The RAG is public**: only publicly redistributable sources (`DATASETS.md` §1). RepeaterBook, HearHam,
   NetFinder, PhishTank and Flipper's unlicensed docs are out.
3. **Verify sources as we go**: each license is checked at download and recorded in the dataset card.
4. The old v0.2 task list (draftbench, qashort, hamexplain, phishgen, codegen) is **dropped**.
5. Code goes to github.com/Ethereal-Delphyn-Development/unofficial-flipperone, branch `llm_0.2`; the RAG goes
   to a public Hugging Face dataset.

Still open: whether to ask Flipper Devices for permission to include docs.flipper.net (Flipper One, Zero,
FlipCTL) in the public RAG. Until then the models learn Flipper One specifics from the openly licensed
firmware and from the user's own notes.

### Writing style (user, 2026-12-09)

- Technical answers in the training data (steps, fixes, configuration, commands, warnings, facts) follow
  Simplified Technical English (ASD-STE100) as summarized in `STYLE.md` §2; everything else stays natural and
  must not sound stiff (§3). User questions stay as people really type them; RAG source texts stay verbatim.
- The ASD-STE100 standard is "all rights reserved" (free to download, not to republish), so it is not in the
  public RAG. The packs carry Wikipedia's CC BY-SA article on STE (pinned revision) and our own guide
  (`STYLE.md`, Apache-2.0) instead. Including the standard itself would need ASD's written permission.
- The teacher comparison has a `style` task, so the teacher picked can write both registers. The data
  generators put the `STYLE.md` rules in their prompts; the checker (`score.style_metrics`) and the judge also
  rate the generated data.

## Flipper basics in every model (user, 2026-12-12)

v0.1 feedback: "how to reboot my Flipper" was answered as if the device were an Amazon Echo ("turn it off and back
on again"). v0.2 adds a `flipper` task kind (`gen_task_data.py --kinds flipper`, 1,800 examples, in every tier's
training mix): what a Flipper Zero and a Flipper One are, how they differ, and basic troubleshooting for each
(restart, frozen device, DFU and firmware recovery, USB, SD card, MCU restarts, logs, disk, packages).

- Every answer is written from a reference: a fact card that states only what the licensed packs say (Flipper Zero
  firmware docs, GPL-3.0; Flipper One MCU firmware docs, MIT; the script asserts the card's key terms are in those
  sources) plus the closest pack passages. The teacher may not guess button combinations or specs; Flipper One
  button combos point to docs.flipper.net/one (not in the RAG: no license).
- 40% of the examples keep the reference out of the training prompt, so the facts are learned without retrieval.
- "My Flipper" means the Flipper One (the device the assistant runs on), plus one sentence for the Zero.
- Rejected automatically: answers naming Alexa, Amazon, Echo, smart speakers or other assistants, answers missing
  the key fact (e.g. LEFT + BACK for a Zero reset), and cited/hidden reference mix-ups. Then Laguna S 2.1 checks
  them against the reference.
- After training: `data/v02/eval/flipper_probes.jsonl` (10 probes in other wording, with must/never terms) runs on
  every model.

## Training decisions (user, 2026-12-13)

- **Wait for all the data**: training starts after the final generation round and its checks. Generation is spread
  so every machine works until the end (the Tiiny no longer carries a long tail on its own).
- **Both a full fine-tune and an adapter (LoRA) version of every non-Ultra model.** The user compares them by hand
  (testers). The Ultras stay LoRA. Full fine-tunes: 4 GB and 8 GB tiers on the Spark/Z13 (128 GB each), the 16 GB
  tier on the Mac Studio (512 GB, MLX; ~320-380 GB for a ~26B model with AdamW). Lower learning rate than LoRA,
  to limit forgetting.
- **Full fine-tunes on three machines, no Thunderbolt link (user, 2026-12-13):** every 4 GB and 8 GB model and Mini
  Pacific / Atlantic (Gemma 4 E2B / E4B, ~60-95 GB) on the Spark or the Z13 alone; Mini Arctic, Antarctic and
  Indian (21-26B, ~250-310 GB) on the Mac. A Spark-Z13 link was ruled out (USB4/Thunderbolt 40 Gb/s ~ 5 GB/s,
  CUDA vs ROCm, and 256 GB is still short for the 21-26B models).
- **Branches per type (user, 2026-12-13):** `v0.1.5.X-full` and `v0.1.5.X-lora` snapshot branches (the same X =
  the same 2-hour mark), plus `full` and `lora` branches that always point at the newest of each; at the end
  `v0.2-full` and `v0.2-lora`, and the version the testers prefer goes to `main`. Ultras: `-lora` only.
  Retention per type: 12 full + 12 LoRA (small models), 5 + 5 (large), ~3.5 TB peak.
- **Snapshots every 2 hours** as v0.1.5.X on branches of each model's Hugging Face repo (main stays on the last
  release until v0.2): adapter + GGUF. Keep the newest 12 for small models, 5 for the large ones; the user's
  budget is ~7 TB. Training saves a checkpoint and continues; conversion and upload run on another machine.
  Full checkpoints (with optimizer state) are backed up to a second machine for resuming.
- **One merged public dataset** on Hugging Face: all training examples (area, writer, checker, license and
  attribution per example, split) plus the knowledge packs, after the privacy scan.
- **Quantization for every model** (generalizes v0.1's quant_search.py, used for Inkling 2 Mini): an importance
  matrix from held-out in-domain text, candidate quantizations under each tier's size budget, measured by KL
  divergence and top-1 agreement against the unquantized fine-tune; the best under budget ships, and both the
  full and the LoRA versions get the same treatment. Thunderbolt between the Spark and the Z13 was considered and
  ruled out for training (different GPU stacks, CUDA and ROCm, can't share a training job efficiently).
- **Why full fine-tunes (user, 2026-12-13):** v0.2 asks for many features at once, and every one must be learned
  accurately. Both versions are set up for that: the full fine-tune with a lower learning rate and some general
  chat mixed in (against forgetting); the LoRA version with a higher rank on all linear layers (attention + MLP).
  The assembler caps each area's share so small areas (Flipper basics, ham radio) are not drowned out. The
  evaluation reports a score per area (held-out split of each area, Flipper probes, eval-only sets) for base,
  LoRA and full versions of every model, next to the testers' comparison.
- **Error-rate loss on the phishing verdict (user's loss, 2026-12-13; `scripts/v02/rate_loss.py`):** the user's
  two-class loss `fnr + fpr + |fnr - fpr|^alpha`, generalized to K classes as `sum_c e_c + sum_{i<j} |e_i - e_j|^alpha`
  (identical for K = 2; tested). Added to the normal loss only at the verdict token, over three outcomes
  (malicious = phishing/scam/malware, spam, legitimate): `total = CE + lambda * rate_loss`. For small batches the
  rates use the dataset's class shares and the imbalance term a running average (the plain batch formula pushes
  the wrong way when a class is missing). Tested first like the full fine-tune: one 4 GB model with and without
  it, compared per area (phishing accuracy, phishing called legitimate on the eval-only sets, everything else
  unchanged); it goes into all models only if it wins. Needs the verdict words' first tokens to differ in each
  model's tokenizer (checked at startup), and the same change in the Mac's MLX training code.
