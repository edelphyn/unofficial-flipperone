# Delphyn v0.2: retrieval (RAG)

Draft, 2026-12-09.

## 1. The idea in one paragraph

The model has no tools, so it cannot "search". Instead the **runtime** searches the on-device knowledge base
for every user turn and puts the best passages into the prompt, numbered, before the model answers. The model
is trained to answer from those passages when they are relevant, cite them as `[n]`, ignore passages that are
off-topic, and say plainly when the reference doesn't cover the question. Nothing in the chat template changes
except a context block, so the same GGUF works with or without the knowledge packs installed.

## 2. Request flow

```
user message
   │
   ├─ 1. query   = last user message (+ the previous user message if the new one is short or refers back:
   │               "and on 2 m?", "what about the second one")
   ├─ 2. lookups = exact matches the runtime can recognize without the model:
   │               file hashes, URLs/domains/IPs (security DB, SECURITY_DB.md), ham call signs and
   │               question IDs (T1A01), CVE IDs, man-page names ("man 5 crontab"), Flipper CLI commands
   ├─ 3. search  = hybrid: SQLite FTS5 BM25  +  vector search (int8 embeddings, sqlite-vec)
   │               merged by reciprocal-rank fusion; per-source caps so one source can't fill the budget
   ├─ 4. select  = top passages until the token budget for the tier is used (table §5), dropping
   │               near-duplicates; exact lookups always go first
   └─ 5. prompt  = system prompt + mode rules + <reference> block + conversation
```

Retrieval runs on every turn but is cheap: FTS5 is milliseconds; the embedding model is small
(§6) and runs on the CPU in ~20-60 ms per query on the RK3576.

### Prompt format (what the model is trained on)

```
<reference>
[1] man iptables-extensions(8) · "conntrack" · Debian 13
...passage text...
[2] tldr nft · "nft"
...passage text...
[3] Security DB · sha256 9f2c… · MalwareBazaar 2026-12-08
family: AgentTesla; first seen 2026-11-30; tags: exe, stealer
</reference>
```

The block goes into the last user turn (not the system prompt), so prompt caching of the fixed system prompt
still works and older turns don't keep stale references. Each passage carries source, title and version so the
model can say where a fact comes from.

### Answer rules (trained)

- Use the reference when it answers the question; cite `[n]` after the sentence that uses it.
- If the reference is irrelevant or partial, say what is missing and answer from general knowledge, marked as
  such ("The reference doesn't cover X; from general knowledge: …"). Never invent a citation.
- Exact lookups win over general knowledge (a hash match, an exam answer key, a CFR rule).
- Security DB "not found" never means "safe" (`SECURITY_DB.md`).
- In *teach* mode, point to where the user can read more (the man page, the doc section).

## 3. Why this design (and what was rejected)

| Option | Verdict |
|---|---|
| Runtime retrieval every turn (chosen) | no tool calls; works with every base model; small models handle it well when trained on it |
| Model emits a search call (v0.1 `knowledge` tool) | that is tool calling, which v0.2 removes |
| Bigger context with whole documents | doesn't fit 4-8 GB devices; slower; worse on small models |
| Fine-tuning the facts into the weights only | stale, can't be updated without retraining, hallucinates exact values (frequencies, flags, rules) |

## 4. Knowledge packs (on the device)

The corpus is split into packs so each RAM/storage tier installs what fits. Each pack is one SQLite file
(FTS5 index + passages + int8 vectors + metadata), versioned and signed.

| Pack | Contents (sources in `DATASETS.md`) | Est. size |
|---|---|---|
| `core` | Flipper One MCU firmware docs, Flipper Zero firmware docs, Debian man pages (sections 1, 5, 8), tldr, Debian/systemd/NetworkManager docs, do/teach help | ~250 MB |
| `code` | C (man 2/3, glibc manual, cppreference), Rust (book, std, Rust by Example, cargo), JS/TS/HTML (MDN subset, React, Node, Ink), Python stdlib, Go, Bash, llama.cpp/ggml, Slint, kernel driver docs | ~500 MB |
| `net` | RFC subset, Linux networking docs, Wireshark/tcpdump/nmap references, ROS 2 docs | ~200 MB |
| `radio` | ham question pools, FCC Parts 97/95/15/90 extracts, band plans, APRS/AX.25 specs, NIFOG, antenna and propagation manuals, emergency-comms guides, radio articles, (no repeater or net listings: none of the sources found allows redistribution) | ~250 MB |
| `security` | MITRE ATT&CK, CISA KEV, CVE/NVD summaries, Sigma rules, OWASP cheat sheets, GTFOBins; plus the separate hash/IOC DB (`SECURITY_DB.md`) | ~600 MB (+ IOC DB) |

Sizes are estimates; the first build measures them. A 4 GB device would install `core` plus whichever
others the user picks.

### Chunking (per source type)

- man pages: one passage per section (NAME+SYNOPSIS always kept together); long OPTIONS lists split by option.
- Markdown/HTML docs: split at headings; ~250-400 tokens; heading path kept as the passage title.
- API references (Rust std, MDN): one item (function/struct/method) per passage.
- Question pools: one question per passage (ID, question, choices, answer, figure reference).
- Regulations: one rule paragraph (e.g., §97.119(a)) per passage, with its citation.
- Code examples stay whole; never split inside a code block.

Every passage stores: source, title path, URL, version/date, license, language.

### Licensing: public only

The knowledge packs are published as a public Hugging Face dataset, so only sources whose license allows
public redistribution go in (`DATASETS.md` §1). Each passage keeps its source URL and license, and the dataset
card lists every source with its license and the attribution it needs (CC BY, CC BY-SA, GFDL, DRL, ATT&CK).
Share-alike sources (CC BY-SA, GFDL) are kept as separate files so their terms are clear.

Not in the packs, unless their owners license them: Flipper's own documentation sites (docs.flipper.net) and
the FlipCTL repository, which carry no license today. The Flipper One MCU firmware (MIT/GPL) and the Flipper
Zero firmware docs (GPL-3.0) are in.

## 5. Context budget per tier (starting point, tuned in testing)

| Device / model tier | Context used | Reference budget | Passages |
|---|---|---|---|
| 4 GB Flipper One | 8K | ~1,500 tokens | 3-4 |
| 8 GB Flipper One | 16K | ~3,000 tokens | 5-6 |
| 16 GB Flipper One (Mini models on the CPU) | 16-32K, set per model from its memory test | ~3,000-6,000 tokens | 5-8 |
| Ultra (desktop/server) | 32K+ | ~6,000 tokens | 8-10 |

## 6. Embedding model (non-Chinese)

Candidates, to benchmark on the corpus (retrieval recall on held-out questions, speed on the RK3576 CPU,
size): Snowflake arctic-embed-xs/s (Apache-2.0, US), Google EmbeddingGemma-300m (Gemma terms), Nomic
embed-text v1.5 (Apache-2.0, US), Microsoft E5-small-v2 (MIT). Excluded: BAAI bge (Chinese), Jina
(German, but the v3+ license is non-commercial), Alibaba GTE (Chinese). Vectors stored int8 (4x smaller
than float32, small recall loss).

**Chosen (2026-12-10): EmbeddingGemma 300M, fine-tuned** on the train split's teacher questions plus ~2,600
realistic search queries. On ~970 held-out realistic queries it finds the right passage first 24% of the time
(stock: 19%) and in the top 5 47% (stock: 38%); the int8 vectors lose nothing measurable (`EMBEDDER_BENCH.md`).
The vectors are in every pack (`vectors` table, int8 + per-vector scale; the `meta` table names the embedder
and its query/document prefixes). The fine-tuned model ships with the packs under the Gemma terms.

**Memory on the 16 GB Flipper One.** The device has no dedicated GPU memory: the OS and services
(~0.5-1 GB under load), the RAG (embedder ~0.3 GB, all packs ~0.35 GB) and ~1 GB of headroom share the 16 GB
with the model, which leaves ~13 GB for the model process. Each Mini CPU model's context size is set from a
CPU-only memory test with a full reference block (`scripts/v02/mem_probe.py`).

## 7. Training for RAG

Most training examples carry a `<reference>` block, built from the real packs, so the model learns to read it:

| Example type | Share | What it teaches |
|---|---|---|
| Relevant passage(s) + distractors | ~50% | find the right passage, cite it, ignore the rest |
| Only distractors | ~20% | notice the reference doesn't cover it; answer from general knowledge, marked, or say "I don't know" |
| Exact lookup hits (hash, call sign, exam ID, CFR rule) | ~10% | trust exact matches over memory |
| No reference block | ~20% | still work without packs installed |

Generation: the teacher (gpt-oss-120b) writes realistic questions *from* passages (so each has a known
answer source), answers them with citations, and a second model (Laguna S 2.1) checks that every cited claim
is in the cited passage. As built (2026-12-10, `gen_rag_answers.py`, `check_answers.py`): the reference holds
the right passage and 4 search look-alikes in random order; about 1 in 6 questions also gets a copy with the
right passage withheld ("not covered"). The checker traces every command, option, path and number to a quote
from a passage or to correct general knowledge; one miss rejects the answer. Distractors are the next search results for the same question (hard negatives), not
random text.

## 8. Testing

- Retrieval: recall@k of the correct passage on held-out questions per pack (target ≥ 90% at the tier's k).
- Answers: correctness and citation faithfulness (claim supported by the cited passage), judged by a model
  other than the one tested, spot-checked by hand.
- "Not covered" behavior: share of distractor-only questions where the model says so instead of inventing.
- Latency on device: retrieval + prompt build under 150 ms on the RK3576.

## 9. Updating packs

Packs are rebuilt by one script (`build_packs.py`, v0.2) from the source list; each pack records source
versions. The device can update packs without changing the model. The security DB updates separately and more
often (`SECURITY_DB.md` §4).
