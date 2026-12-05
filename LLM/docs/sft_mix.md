# SFT data mix (round 1 snapshot, 2026-12-02)

Built by `scripts/build_sft_mix.py` (seed 0). Outputs: `data/sft/{gemma,lfm3,granite,lfm25,e4b}.jsonl`,
`data/sft/<model>.sample.md` (5 rendered examples with the trained spans marked `⟦TRAIN⟧`), and
`data/sft/stats.json` (every count below, machine-readable). The script docstring states every rule.

**This build used a genfull snapshot of 1,722 lines.** Re-run the same command once genfull reaches 3,000:

    envs/train/bin/python scripts/build_sft_mix.py            # all models, --seed 0
    envs/train/bin/python scripts/build_sft_mix.py --models gemma,lfm3

**Run time:** about 6 minutes for all five models on the CPU (4 threads: the main process plus 3
single-threaded tokenizer workers, run under `nice`). That is about 48 s of source preparation
(of which 3 s is dedup with a warm embedding cache) and 45-65 s per model, including the ×2
upsampling pass. Expect about 8 minutes at 3,000 genfull samples. New prompt embeddings are cached in
`data/sft/.cache/prompt_emb.npz`. The generator's own cache `data/gen/.cache/prompt_emb.npz` is only
read, never written.

## Format (what train_sft.py sees)

`{"messages", "tools", "reasoning": null, "source"}`. The message shape is the same as `data/gen`:
tool calls are `{"type":"function","function":{"name","arguments":<dict>}}` and tool results are
`{"role":"tool","name","content":<str>}`. train_sft trains every assistant turn and never renders
anything after the last assistant message. So **records that end on a tool call (cmdbench,
nl2bash, xlam, escalate) end there**. The call is trained and no tool output is invented. All
records were encoded with `train_sft.encode` itself (the same masks training will use). The
samples confirm that for every template the trained span of a final call contains the call plus
the template's end-of-call token (`<|tool_response>` for Gemma, `<|im_end|>` for LFM, and
`<|end_of_text|>` for Granite). That is the same text as a call made in the middle of a conversation.

## Per-model results

| model | examples | tokens | loss tokens | generated share of loss (before ×2) | escalate copies | dropped >8192 tok |
|---|---|---|---|---|---|---|
| gemma (E2B) | 8,840 | 25.2M | 2.36M | 44.9% (29.1%) | 102 | 161 gen, 3 oiuae |
| lfm3 | 8,885 | 25.9M | 2.35M | 46.1% (30.1%) | 102 | 138 gen, 2 oiuae (+2 trendyol unusable) |
| granite | 8,882 | 27.9M | 2.30M | 46.0% (30.0%) | 102 | 141 gen, 2 oiuae |
| lfm25 | 8,848 | 28.2M | 2.32M | 44.9% (29.0%) | 102 | 156 gen, 1 offsec, 3 oiuae |
| e4b | 8,739 | 24.6M | 2.36M | 44.8% (28.8%) | – (never) | 160 gen, 3 oiuae |

There were no chat-template exceptions in any source for any model. The generated share was below 35% for every model, so
**every model got a second copy of each generated conversation** (`gen-x2:*`, with fresh network
randomisation and a fresh escalate-offer choice).

Gemma by source (the other models are within a few % of this; see stats.json):

| source | examples | tokens | loss tokens | escalate offered |
|---|---|---|---|---|
| gen (generated tool conversations) | 1,600 | 6.08M | 527K | 733 |
| gen-x2 (upsampled copy) | 1,601 | 6.08M | 527K | 714 |
| gen-escalate | 102 | 0.30M | 6.6K | 102 |
| cmdbench (train split) | 1,000 | 2.82M | 31K | 533 |
| nl2bash | 400 | 1.12M | 12K | 205 |
| xlam | 400 | 0.15M | 17K | own tools |
| glaive v2 | 300 | 0.09M | 28K | own tools |
| hermes func-calling | 300 | 0.43M | 132K | own tools |
| nemotron | 800 | 2.57M | 272K | own tools |
| se (Stack Exchange) | 700 | 2.18M | 108K | 340 |
| trendyol | 400 | 1.27M | 158K | 215 |
| offsec | 200 | 0.67M | 61K | 89 |
| oiuae (16 ARVO + 284 NVD) | 297 | 0.94M | 82K | 144 |
| smoltalk (chat, tools null) | 740 | 0.52M | 402K | – |

## Generated data: drops

| file | read | invalid call | asks authorization | near-dup of val150 | near-dup | kept |
|---|---|---|---|---|---|---|
| genfull (snapshot) | 1,722 | 0 | 1 | 11 | 48 | 1,662 |
| valfix | 41 | 0 | 2 | 0 | 2 | 37 |
| fzfix-check2 | 8 | 0 | 0 | 0 | 0 | 8 |
| fzfix-check | 9 | 0 | 0 | 1 | 1 | 7 |
| pilot_sim22 | 1 | 0 | 0 | 0 | 0 | 1 |
| pilot_24tools | 8 | 0 | 0 | 0 | 0 | 8 |
| pilot_oldtools | 14 | 4 (`run_shell`, old tool set) | 0 | 0 | 0 | 10 |
| pilot | 30 | 0 | 0 | 1 | 1 | 28 |
| **total** | | **4** | **3** | **13** | **52** | **1,761** |

val150 itself is never included. Dedup used prompt_index with bge-small embeddings (cosine ≥ 0.93).
val150 claims first, then the files in the order above, newest preferred. Only samples that pass
validation claim a slot. Kept by category: single_tool 362, multi_tool 229, flipper_zero 229,
clarify 209, complex 182, no_tool 142, authorization 139, knowledge 111, tool_error 100, unavailable 56.

Network randomisation: 437 conversations were mapped to a new private domain and /24, and 84 that mention
the lab kept `lab.internal`/10.89.50 (the 20% rule). 1,240 conversations do not mention the lab
at all. I checked every randomised conversation: no leftover `10.89.50`/`lab.internal`/`50.89.10.in-addr.arpa`,
and every tool result that was valid JSON before is still valid JSON. The mapping also covers reverse-DNS
names, the short form `10.89.50/24`, and domains right after a JSON `\n`/`\t` escape inside tool
output (for example `dig` output).

## Decisions where the spec was ambiguous

- **How escalation copies end.** `data/tools/build_tools.py` states the runtime contract ("the
  escalated model's answer is shown to the user directly and ends the turn … training samples end
  at the escalate call"). So escalation copies are `system, user, assistant→escalate(task=<user
  request verbatim>)` and nothing else. I did not store the teacher answer as a tool message,
  because train_sft would never render it, and I did not invent a filler assistant turn.
- **Which samples become escalation copies.** 40% of `complex` samples (67) plus 25% of
  multi_tool samples with ≥5 calls (35). That is 102 per escalate-capable model. Those originals, and
  *all* complex originals, never get escalate offered. Otherwise the model would see "escalate
  offered, complex task, solved locally", which contradicts both the copies and eval_harness
  (it expects escalate for every complex request when escalate is offered). Every other record that uses our tools gets
  the full list on ~50% of samples, chosen deterministically per sample. ARVO code-review Q&A is never
  offered escalate (it is exactly the "tricky code" escalate describes).
- **cmdbench routing.** security_tool if the executable is in gen_tool_data's routing set
  (SEC_HAZARD ∪ SEC_PASSIVE ∪ the curated list) and has no shell syntax, otherwise
  linux_command. The result is only **16 of 1,000 security_tool**: cmdbench train covers 962 mostly niche
  executables (gdb, llvm-*, readpe, ...), and few of them are in the routing set. I capped the set at 2 per
  executable, preferred PASS_EXECUTED rows, and dropped 53 train rows whose query or command also occurs in test.
- **nl2bash-verified.** Each row is a sandbox task. I used the manifest's *original* NL2Bash pair.
  The "mutated" pairs read like harness chores ("… produce a sandboxes task in /output/generated_task").
  The originals are not the execution-verified part and NL2Bash is known to be noisy.
- **System prompts.** Generated data, cmdbench, nl2bash and Q&A use `gen_tool_data.SYSTEM` with
  our tools. xlam, glaive and hermes have no system prompt, because the Flipper prompt would contradict their
  tools. Nemotron keeps its own policy system prompt.
- **Nemotron.** I used one record per trajectory (the deepest step) and dropped the reasoning items.
- **Hermes.** I used only `func-calling.json` (multi-turn, with tool responses). The single-turn file is the same
  conversations truncated, and glaive-5k overlaps glaive v2.
- **Glaive.** I merged its separate "narration" and "call" assistant turns into one turn, which was needed
  for prefix stability. Records with "as an AI" boilerplate were dropped.
- **Chat size.** smoltalk = len(non-chat)/9 = 740 examples (≈8.4% of the final example count after ×2).
- **Q&A.** Stack Exchange uses train split, accepted answers and highest score first, with site quotas: security 200,
  networkengineering 140, unix 140, serverfault 70, superuser 40, reverseengineering 40,
  askubuntu 30, iot 20, raspberrypi 20. `source` = `se:<site>:<question url>`.
  OffsecCyber: web_offensive 70, h1 40, portswigger 30, qwen_cve 30, NVD 30. "segment k/n"
  reference dumps and flagged negatives are excluded. Trendyol text is double-escaped (`\\n`) and is decoded.
  The answer filter allows ≤1,500 Gemma tokens and rejects images, "as an AI language model" and very short answers.

## Surprising / worth knowing

- **About 9% of generated conversations exceed 8,192 tokens** (138-161 per model). These are the longest
  complex and multi_tool rollouts. The 23-tool block alone costs about 2.5-3K tokens per sample. They are
  silently lost from the originals (their escalation copies survive because those are short). Options:
  raise max_len for these models, or trim tool results.
- **Generated loss share was only about 29-30% before upsampling**, so the ×2 copy was applied everywhere. With
  train_sft's 2 epochs, each generated conversation is seen 4 times. At 3,000 genfull samples
  the share should pass 35% without upsampling, and the copy will then switch off automatically.
- Gemma's template forced train_sft to drop the narration next to tool calls in 195 generated
  conversations (plus 9 glaive). That is train_sft's existing fallback.
- smoltalk is only 8% of examples but about 17% of loss tokens, because every token of it is an assistant answer.
- Simulated tool results sometimes editorialise. For example, an `i2c_transfer` result carries an
  `"assessment"` field explaining what the bytes mean (see the gemma sample). This is a generator issue and is worth
  a reject rule.
- ARVO (oi-uae vuln-fix) mostly contains whole source files. Only 16 fit the filters, and NVD filled the rest of the 300.

## Not done / not verified

- I did not verify determinism with two identical runs, because genfull grew between my runs. All
  randomness is seeded from `--seed` and stable hashes (no Python `hash()`), so I expect it to be deterministic.
- I did not train or load any model. Template and mask correctness rest on train_sft.encode plus my eyeballing of
  the sample files.
- I did not review licences. Stack Exchange is CC BY-SA 4.0 (share-alike; the per-record URL is kept for
  attribution). Check the other sets before release.
