#!/usr/bin/env python3
"""Build the SFT training mix for every Flipper One model: data/sft/<model>.jsonl.

Output records are what scripts/train_sft.py consumes:
  {"messages": [...OpenAI format...], "tools": [...] | null, "reasoning": null, "source": ".."}
Assistant tool calls are {"type": "function", "function": {"name", "arguments": <dict>}} and tool
results {"role": "tool", "name", "content": <str>} (same shape as data/gen). train_sft renders
the conversation turn by turn and trains on assistant turns only; anything after the LAST
assistant message is never rendered, so a record may end on an assistant tool call (the call
is trained, no output is invented). `reasoning` is always null (no model here trains on traces).

Models (tokenizer/chat template from train_sft.CFG[model]["base"]):
  gemma (Gemma 4 E2B), lfm3 (LFM3-1.7B, enable_thinking=False), granite (Granite 4.2 8B),
  lfm25 (LFM2.5-1.2B), e4b (Gemma 4 E4B): escalate offered.   dory (Dory 1.0 4B), gemma26
  (Gemma 4 26B A4B), inkling (Inkling 2 Mini): escalation targets only, never offered.

Sources and rules
1. Generated tool conversations (data/gen: genfull, valfix, fzfix-check*, pilot*) - the core.
   * data/gen/val150.jsonl is held out entirely (it is the eval set) and any sample whose user
     request is a near-duplicate of a val150 request is dropped.
   * genfull is read as a snapshot (a generator may be appending; a partial last line is ignored).
   * The system prompt is replaced by gen_tool_data.SYSTEM (identical for current files).
   * Every tool call is validated against the CURRENT data/tools/tools.json (tool exists,
     arguments are a JSON object that matches the JSON schema: required keys, enums, types).
     security_tool args given as a list of strings are joined to the documented string form (as
     gen_tool_data.validate_call does). One invalid call drops the sample (counts per file).
   * Samples must end on a plain assistant answer.
   * category != "authorization" and gen_tool_data.asks_authorization(final answer) -> dropped.
   * Near-duplicates (scripts/prompt_index.py, Granite Embedding small cosine >= 0.96) are dropped: val150 is
     claimed first, then genfull, valfix, fzfix-check2, fzfix-check, pilot_sim22, pilot_24tools,
     pilot_oldtools, pilot (newest preferred). Only valid samples claim, so an invalid sample never
     blocks a valid paraphrase. Embeddings: shared cache data/gen/.cache/prompt_emb.granite.npz is READ;
     new embeddings are written to data/sft/.cache/prompt_emb.granite.npz (never into data/gen, where
     the running generator writes its own cache).
   * Lab network randomisation per conversation (80%; 20% keep the lab names): the domain
     lab.internal -> one private domain (corp.local, home.arpa, office.lan, <word>.internal...)
     and the lab subnet 10.89.50.0/24 -> a random RFC1918 /24 (10.x.y / 172.16-31.x / 192.168.x)
     that does not already occur in the conversation, host octets unchanged, also in reverse-DNS
     names (5.50.89.10.in-addr.arpa) and short forms (10.89.50/24). Applied to every string of
     every message (user, assistant, tool-call arguments recursively, tool results). Replacements
     use only [0-9a-z.-], so JSON inside tool results stays valid.
   * Training records keep only `source` = "gen:<file>:<category>" (no other metadata).
2. cmdbench TRAIN split only (the test split is the eval): query -> assistant calls security_tool
   (executable in gen_tool_data's security-tool routing set SEC_HAZARD | SEC_PASSIVE | the curated
   list, and no shell syntax) else linux_command. The record ends on the call (no invented
   output). Train rows whose query/command also occurs in the test split are dropped. At most
   2 per executable, PASS_EXECUTED preferred; cap 1,000.
3. nl2bash-verified: the task manifests' ORIGINAL NL2Bash pair (original_nl -> original_bash);
   the "mutated" pairs describe sandbox-harness chores ("... produce a sandboxes task in
   /output/generated_task") and are not natural requests. -> linux_command, ends on the call.
   Deduplicated by request; cap 400.
4. Function-calling sets with their OWN tools (generic tool use): xlam 400 (single assistant turn
   of calls, ends on the calls; xlam's type names are converted to JSON schema), glaive v2 300,
   hermes func-calling (multi-turn file) 300, Nemotron conversational tool use 800 (one step per
   trajectory, the deepest; its policy system prompt is kept, reasoning items dropped). Only
   records whose every call parses and names a listed tool with an object of arguments are kept.
   FC records get no system prompt (our Flipper prompt would contradict their tools), except
   Nemotron's own. ToolACE is NOT used.
5. Security / networking Q&A, no tool calls, system = SYSTEM and tools = ours (learn when NOT to
   call): Stack Exchange quick.jsonl (train split, accepted answers, highest score first, per-site
   quotas over security / networkengineering / unix-ish sites; source "se:<site>:<url>"), Trendyol
   (escape-decoded) 400, OffsecCyber train 200 (no CVE reference "segment k/n" dumps, no flagged
   negatives), oi-uae ARVO + NVD sample 300. Answers over 1,500 tokens (Gemma tokenizer) or with
   obvious junk (images, "as an AI language model", tiny answers) are dropped.
6. General chat: smol-smoltalk (short/medium conversations, tools = null) ~10% of the mix.

Escalate (gemma, lfm3, granite, lfm25)
   * Records that use our tools get the FULL list incl. escalate on ~50% (deterministic per
     sample) and the list without escalate on the rest - except: generated "complex" samples and
     any sample that has an escalation copy never get escalate offered (offering it and then
     not escalating would contradict the escalation copies and the eval, which expects escalate
     for complex requests when it is offered), and ARVO code-review Q&A never gets it.
   * Escalation copies (ADDITIONAL to the originals): ~40% of generated "complex" samples plus
     ~25% of long multi_tool samples (>= 5 calls). Trajectory: system, user, assistant calls
     escalate(task=<the user's request verbatim>) and the record ENDS there. data/tools/
     build_tools.py fixes the runtime contract: "the escalated model's answer is shown to the user
     directly and ends the turn; the calling model never relays it, so training samples end at
     the escalate call". The teacher's answer is therefore not stored (train_sft would not render
     a trailing tool message anyway) and no filler assistant turn is invented.
   * e4b: escalate never offered, no escalation copies.

Per model: every record is encoded with train_sft.encode (the exact masks training will see);
records that fail (template error, > 16,384 tokens = train_sft max_len, no loss tokens) are
dropped and counted per source. If generated conversations give < 35% of the loss tokens, a
second copy of each (fresh network randomisation / escalate choice) is added. The mix is
shuffled with --seed. data/sft/<model>.sample.md shows 5 rendered examples with the trained
spans marked; data/sft/stats.json has all counts.

Usage: envs/train/bin/python scripts/build_sft_mix.py [--seed 0] [--models gemma,lfm3,...]
CPU only, at most 4 threads (--workers 3 tokenizer processes + this one).
"""
import argparse
import collections
import gzip
import hashlib
import io
import json
import os
import random
import re
import shlex
import sys
import tarfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
_argv, sys.argv = sys.argv, sys.argv[:1]  # gen_tool_data parses nothing at import (only in main)
import gen_tool_data as G  # noqa: E402
import debianize  # noqa: E402  (old lab data -> Debian 13 arm64 device)
sys.argv = _argv
import jsonschema  # noqa: E402

SYSTEM = G.SYSTEM_RUNTIME  # fixed runtime prompt; the user switches do/teach style in the chat
ALL_TOOLS = json.loads((ROOT / "data/tools/tools.json").read_text())
NO_ESC = [t for t in ALL_TOOLS if t["function"]["name"] != "escalate"]
SCHEMA = {t["function"]["name"]: t["function"]["parameters"] for t in ALL_TOOLS}
SEC_ROUTE = G.SEC_HAZARD | G.SEC_PASSIVE | {
    "nmap", "tshark", "tcpdump", "binwalk", "masscan", "nikto", "sqlmap", "hydra", "aircrack-ng",
    "airodump-ng", "airmon-ng", "wifite", "bettercap", "responder", "gobuster", "ffuf", "whatweb",
    "sslscan", "enum4linux", "smbclient", "hashcat", "john", "msfconsole", "searchsploit",
    "netdiscover", "arp-scan", "hcxdumptool"}
MODELS = ["gemma", "lfm3", "granite", "lfm25", "e4b", "dory", "gemma26", "inkling", "ultra"]
# Models that are a DEFAULT somewhere (escalate offered in about half the samples). E4B became a
# 16 GB default (Delphyn Mini Atlantic) on 2026-12-05; dory, gemma26 and inkling are only ever
# escalation targets, so escalate is never offered to them.
ESC_MODELS = {"gemma", "lfm3", "granite", "lfm25", "e4b"}
MAX_LEN = 16384  # = train_sft max_len (raised from 8,192 on 2026-12-02: keeps long multi-step tasks; NPU context cap is 16K)
GEN_DIR = ROOT / "data/gen"
OUT = ROOT / "data/sft"
GEN_ORDER = ["genfull", "valfix", "fzfix-check2", "fzfix-check", "pilot_sim22", "pilot_24tools",
             "pilot_oldtools", "pilot"]
# Data policy (user 2026-12-02): no data generated by Chinese models. cmdbench (Qwen3-Max) and
# Nemotron agentic tool use (Qwen3/DeepSeek) are not used for training; xLAM keeps only its
# Mixtral-generated part; OffsecCyber drops qwen_cve; smoltalk drops its Qwen2.5-72B subsets.
CAPS = dict(cmdbench=0, tldr=1000, nl2bash=400, xlam=800, glaive=300, hermes=300, nemotron=0,
            se=700, trendyol=400, offsec=200, oiuae=300)
SE_QUOTA = {"security.stackexchange.com": 200, "networkengineering.stackexchange.com": 140,
            "unix.stackexchange.com": 140, "serverfault.com": 70, "askubuntu.com": 30,
            "superuser.com": 40, "reverseengineering.stackexchange.com": 40,
            "iot.stackexchange.com": 20, "raspberrypi.stackexchange.com": 20,
            # general radio / antenna knowledge (user request 2026-12-03)
            "ham.stackexchange.com": 300, "electronics.stackexchange.com": 150}
# Sites where only questions with one of these tags count (Electronics.SE: its RF / radio part).
SE_TAGS = {"electronics.stackexchange.com": {
    "rf", "antenna", "antennas", "radio", "sdr", "software-defined-radio", "transmitter", "receiver",
    "rf-amplifier", "impedance-matching", "transmission-line", "coax", "propagation", "modulation",
    "lora", "pcb-antenna", "emc", "oscillator", "mixer", "balun", "swr", "vswr", "smith-chart"}}
QA_MAX_TOKENS = 1500
GEN_SHARE_TARGET = 0.35
SEED = 0


def h01(*parts):
    """Deterministic uniform [0,1) from the seed and the given parts."""
    d = hashlib.sha256("|".join(map(str, (SEED,) + parts)).encode()).digest()
    return int.from_bytes(d[:8], "big") / 2 ** 64


def read_jsonl(path, snapshot=False):
    data = Path(path).read_bytes()
    lines = data.split(b"\n")
    if snapshot and not data.endswith(b"\n"):
        lines = lines[:-1]  # partial line being written
    out = []
    for ln in lines:
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
    return out


def tool_rec(messages, tools_mode, source, uid, own_tools=None, kind="other", category=None):
    """Internal record. tools_mode: ours_choice | ours_never | ours_always | own | none."""
    return {"messages": messages, "tools_mode": tools_mode, "own_tools": own_tools,
            "source": source, "uid": uid, "kind": kind, "category": category}


def call(name, args, content=""):
    return {"role": "assistant", "content": content,
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]}


# ---------------------------------------------------------------------------------------------
# 1. generated conversations
def validate_args(name, args):
    if name not in SCHEMA:
        return None, f"unknown tool {name}"
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except json.JSONDecodeError:
            return None, "arguments not JSON"
    if not isinstance(args, dict):
        return None, "arguments not an object"
    if name == "security_tool" and isinstance(args.get("args"), list) and \
            all(isinstance(x, str) for x in args["args"]):
        args = dict(args, args=shlex.join(args["args"]))
    try:
        jsonschema.validate(args, SCHEMA[name])
    except jsonschema.ValidationError as e:
        return None, f"schema {name}: {e.message[:80]}"
    return args, None


DOMAINS = ["corp.local", "home.arpa", "office.lan", "lan", "home.lan", "internal", "corp.internal",
           "acme.internal", "branch.corp.local", "lab.home.arpa", "dev.local", "test.lan",
           "net.internal", "hq.lan", "workshop.lan", "office.internal", "site1.corp", "int.example.com",
           "secnet.internal", "garage.lan", "studio.home.arpa", "makerspace.lan", "ops.internal"]
LAB_IP = re.compile(r"(?<![\d.])10\.89\.50(?!\d)")
LAB_REV = re.compile(r"(?<![\d.])((?:\d{1,3}\.)?)50\.89\.10(?=\.in-addr\.arpa)")
LAB_DOM = re.compile(r"(?:(?<![A-Za-z0-9-])|(?<=\\[ntr]))lab\.internal(?![A-Za-z0-9-])")  # also after a JSON \n/\t escape
PREFIX = re.compile(r"(?<![\d.])(\d{1,3}\.\d{1,3}\.\d{1,3})(?=\.\d)")


def conv_strings(msgs):
    def walk(x):
        if isinstance(x, str):
            yield x
        elif isinstance(x, dict):
            for v in x.values():
                yield from walk(v)
        elif isinstance(x, list):
            for v in x:
                yield from walk(v)
    return walk(msgs)


def map_strings(x, f):
    if isinstance(x, str):
        return f(x)
    if isinstance(x, dict):
        return {k: (v if k in ("role", "name", "type") else map_strings(v, f)) for k, v in x.items()}
    if isinstance(x, list):
        return [map_strings(v, f) for v in x]
    return x


def randomize_network(msgs, key):
    """Returns (messages, mapping or None)."""
    text = "\n".join(conv_strings(msgs))
    if not (LAB_IP.search(text) or LAB_DOM.search(text) or LAB_REV.search(text)):
        return msgs, None
    if h01("net-keep", key) < 0.2:
        return msgs, None
    rng = random.Random(f"{SEED}|net|{key}")
    used = set(PREFIX.findall(text))
    for _ in range(100):
        fam = rng.random()
        if fam < 0.4:
            pre = f"10.{rng.randint(0, 255)}.{rng.randint(0, 255)}"
        elif fam < 0.65:
            pre = f"172.{rng.randint(16, 31)}.{rng.randint(0, 255)}"
        else:
            pre = f"192.168.{rng.randint(0, 255)}"
        if pre not in used and pre != "10.89.50":
            break
    dom = rng.choice(DOMAINS)
    if dom in ("internal",) or rng.random() < 0.25:  # <word>.internal variety
        dom = rng.choice(["acme", "blue", "kestrel", "orchard", "harbor", "nimbus", "granite",
                          "maple", "falcon", "cedar", "delta", "atlas"]) + "." + \
            rng.choice(["internal", "lan", "local", "home.arpa"])
    rev = ".".join(reversed(pre.split(".")))

    def f(s):
        s = LAB_IP.sub(pre, s)
        s = LAB_REV.sub(lambda m: m.group(1) + rev, s)
        return LAB_DOM.sub(dom, s)
    return map_strings(msgs, f), {"subnet": pre, "domain": dom}


def load_generated(stats):
    """Valid, deduplicated generated samples (model independent, before network randomisation)."""
    import prompt_index as PI
    st = stats.setdefault("generated", {})
    per_file = {}
    valid = []
    for name in GEN_ORDER:
        p = GEN_DIR / f"{name}.jsonl"
        if not p.exists():
            continue
        recs = read_jsonl(p, snapshot=True)
        c = collections.Counter(read=len(recs))
        for r in recs:
            msgs, why = debianize.clean(r.get("messages") or [])  # old lab data -> Debian arm64 device
            if why:
                c["drop_" + why.split(":")[0].replace(" ", "_")] += 1
                continue
            if len(msgs) < 3 or msgs[1].get("role") != "user":
                c["drop_malformed"] += 1
                continue
            last = msgs[-1]
            if last.get("role") != "assistant" or last.get("tool_calls") or not (last.get("content") or "").strip():
                c["drop_no_final_answer"] += 1
                continue
            bad = None
            new = []
            for m in msgs:
                m = {k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "name")}
                if m.get("tool_calls"):
                    calls = []
                    for tc in m["tool_calls"]:
                        fn = tc.get("function", {})
                        args, err = validate_args(fn.get("name"), fn.get("arguments"))
                        if err:
                            bad = err
                            break
                        calls.append({"type": "function", "function": {"name": fn["name"], "arguments": args}})
                    if bad:
                        break
                    m["tool_calls"] = calls
                    m["content"] = m.get("content") or ""
                if m["role"] == "system":
                    if m["content"] != SYSTEM:
                        c["system_replaced"] += 1
                    m["content"] = SYSTEM
                new.append(m)
            if bad:
                c["drop_invalid_call"] += 1
                c["invalid:" + re.sub(r"'.*", "", bad)[:60]] += 1
                continue
            if new[0]["role"] != "system":
                new.insert(0, {"role": "system", "content": SYSTEM})
            cat = r.get("category", "?")
            if cat != "authorization" and G.asks_authorization(new[-1]["content"]):
                c["drop_asks_authorization"] += 1
                continue
            valid.append({"file": name, "id": r.get("id") or hashlib.sha1(json.dumps(msgs).encode()).hexdigest()[:16],
                          "category": cat, "messages": new, "n_calls": sum(len(m.get("tool_calls") or []) for m in new),
                          "user": next(m["content"] for m in new if m["role"] == "user")})
        per_file[name] = c

    # near-duplicate removal (val150 claimed first)
    t = time.time()
    shared = PI.CACHE
    idx = PI.PromptIndex()
    own_cache = OUT / ".cache/prompt_emb.granite.npz"
    if idx.emb:
        import numpy as np
        if own_cache.exists():
            z = np.load(own_cache)
            for k, v in zip(z["keys"].tolist(), z["vecs"]):
                idx.emb.cache.setdefault(k, v)
        PI.CACHE = own_cache  # never write into data/gen
        own_cache.parent.mkdir(parents=True, exist_ok=True)
    val = [r for r in read_jsonl(GEN_DIR / "val150.jsonl") if PI.user_text(r)]
    if idx.emb:
        idx.emb([PI.user_text(r) for r in val] + [v["user"] for v in valid])
    for r in val:
        idx.claim("val150", PI.user_text(r))
    n_val = len(idx.texts)
    val_texts = set(idx.texts)
    kept = []
    for v in valid:
        d = idx.claim(v["category"], v["user"])
        if d is None:
            kept.append(v)
            continue
        dup_of_val = d[0] in val_texts and idx.texts.index(d[0]) < n_val
        per_file[v["file"]]["drop_near_dup_val150" if dup_of_val else "drop_near_dup"] += 1
    if idx.emb:
        idx.emb.save()
    PI.CACHE = shared
    st["dedup_seconds"] = round(time.time() - t, 1)
    st["dedup_method"] = f"embeddings {PI.EMB_NAME} >={PI.DUP_T}" if idx.emb else "lexical fallback"
    for name, c in per_file.items():
        c["kept"] = sum(1 for v in kept if v["file"] == name)
    st["per_file"] = {k: dict(v) for k, v in per_file.items()}
    st["kept_by_category"] = dict(collections.Counter(v["category"] for v in kept))
    return kept


def strip_editorial_msgs(msgs):
    """Drop commentary fields ("note", "assessment"...) from simulated tool results: real tools
    never print them (gen_tool_data.strip_editorial; the simulator now also strips them itself)."""
    out, n = [], 0
    for m in msgs:
        if m.get("role") == "tool":
            try:
                obj = json.loads(m["content"])
            except (json.JSONDecodeError, TypeError):
                out.append(m)
                continue
            clean = G.strip_editorial(m.get("name", ""), obj)
            if clean != obj:
                n += 1
                m = {**m, "content": json.dumps(clean, ensure_ascii=False, indent=1)}
        out.append(m)
    return out, n


PLACEHOLDER_POOLS = {
    "doorbell_433.sub": ["front_doorbell.sub", "doorbell_chime.sub", "ring_433.sub", "porch_bell.sub", "bell_315.sub"],
    "gate_remote.sub": ["garage_door.sub", "driveway_gate.sub", "shed_remote.sub", "barrier_433.sub", "garage_868.sub"],
    "RAW_20260412-101533.sub": ["RAW_20261103-184212.sub", "RAW_20260929-071455.sub", "RAW_20261117-220931.sub",
                                "RAW_20260814-133007.sub", "RAW_20261201-090418.sub"],
    "test_tag.nfc": ["office_badge.nfc", "ntag215_demo.nfc", "transit_card.nfc", "hotel_key.nfc", "my_tag.nfc"],
}


def rename_placeholders(msgs, key):
    """Replace the format reference's placeholder file names (copied by early simulator runs) with
    varied names, consistently in every message of the conversation."""
    blob = json.dumps(msgs, ensure_ascii=False)
    if not any(p in blob for p in PLACEHOLDER_POOLS):
        return msgs
    for p, pool in PLACEHOLDER_POOLS.items():
        blob = blob.replace(p, pool[int(h01("ph", key, p) * len(pool))])
    return json.loads(blob)


def do_style(msgs):
    """Default "do" style: act quietly (no narration next to tool calls); final answer unchanged."""
    return [dict(m, content="") if m["role"] == "assistant" and m.get("tool_calls") else m for m in msgs]


def generated_records(kept, stats):
    recs = []
    esc_ids = set()
    for v in kept:
        if v["category"] == "complex" and h01("esc", v["id"]) < 0.40:
            esc_ids.add(v["id"])
        elif v["category"] == "multi_tool" and v["n_calls"] >= 5 and h01("esc", v["id"]) < 0.25:
            esc_ids.add(v["id"])
    netc = collections.Counter()
    for v in kept:
        v["messages"], n_ed = strip_editorial_msgs(rename_placeholders(v["messages"], v["id"]))
        stats["tool_results_editorial_fields_stripped"] = stats.get("tool_results_editorial_fields_stripped", 0) + n_ed
        msgs, mp = randomize_network(do_style(v["messages"]), v["id"])
        has_lab = bool(LAB_IP.search(json.dumps(v["messages"])) or LAB_DOM.search(json.dumps(v["messages"])))
        netc["randomized" if mp else "kept_lab_names (20%)" if has_lab else "no_lab_references"] += 1
        mode = "ours_never" if (v["category"] == "complex" or v["id"] in esc_ids) else "ours_choice"
        recs.append(tool_rec(msgs, mode, f"gen:{v['file']}:{v['category']}", v["id"], kind="gen",
                             category=v["category"]))
        if v["id"] in esc_ids:
            sys_u = msgs[:2]
            task = sys_u[1]["content"].strip()
            recs.append(tool_rec(sys_u + [call("escalate", {"task": task})], "ours_always",
                                 f"gen-escalate:{v['file']}:{v['category']}", v["id"] + ":esc",
                                 kind="gen_esc", category=v["category"]))
    stats["generated"]["network"] = dict(netc)
    stats["generated"]["escalation_copies"] = dict(collections.Counter(
        v["category"] for v in kept if v["id"] in esc_ids))
    return recs


# ---------------------------------------------------------------------------------------------
# 1b. do/teach styles switched by the USER in the chat (user decision 2026-12-02)
#   gen_teach  teach variants (data/teach/teach.jsonl, scripts/gen_teach_variants.py): the user's
#              message carries a learning cue, the assistant explains every step.
#   gen_chain  two requests in one chat, built from kept conversations:
#              persist  : teach request -> next request WITHOUT a cue, still answered in teach style
#              off      : teach request -> "just do it" cue + next request -> do style
#              on_only  : "from now on, teach me" -> short ack -> request (no cue) -> teach style
#              off_only : teach request -> "quiet mode" -> short ack -> request -> do style
#   gen_docue  single requests with an explicit do cue ("just do it, no explanation") -> do style
TEACH_FILE = ROOT / "data/teach/teach.jsonl"
TEACH_ON = ["From now on, explain what you're doing as you go. I want to learn this stuff.",
            "Teach mode please: walk me through everything you do today.",
            "Can you explain each step from here on? I'm trying to learn.",
            "For the rest of this session, show me the commands and why you use them.",
            "I want to actually understand this. Explain as you go from now on.",
            "Switch to teaching me: what you run, why, and how to read the output.",
            "Teach mode on.",
            "Be my tutor for a bit: explain every step and the exact commands.",
            "I'm new to this. Please explain what you do from now on.",
            "Can you start explaining your steps? I want to be able to do this myself."]
TEACH_ACK = ["Sure, I'll explain each step and the commands as we go.",
             "Got it. From now on I'll walk you through what I run and why.",
             "Okay, teaching mode: I'll show the commands and how to read the results.",
             "Will do. I'll explain every step so you can repeat it yourself."]
DO_OFF = ["Thanks, I've got the idea now. No need to explain anymore.",
          "Quiet mode please, just results from here on.",
          "Teach mode off.",
          "Okay, you can stop explaining. Just do things from now on.",
          "Got it, thanks. Keep it short from now on."]
DO_ACK = ["Okay, I'll keep it short.", "Got it, just results from here.", "Sure, quiet mode.",
          "Understood, I'll skip the explanations."]
DO_PREFIX = ["Just do it, no need to explain: ", "No explanation needed, just ", "Quick, no walkthrough: ",
             "Don't explain, just do it: ", "Skip the explanations: "]
DO_SUFFIX = [" Just do it, no need to explain.", " No walkthrough, just the result.",
             " Keep it short, I don't need the explanation.", " Just get it done quietly."]
# Q&A in two modes (user 2026-12-02): learn = question + learning cue -> full original answer;
# result = plain question -> short direct answer (data/teach/qa_short.jsonl, gen_qa_short.py).
QA_SHORT_FILE = ROOT / "data/teach/qa_short.jsonl"
LEARN_PREFIX = ["Explain this so I really understand it: ", "Can you walk me through this? ",
                "I want to learn the details here. ", "Teach me: ", "Help me understand this properly: "]
LEARN_SUFFIX = ["\n\nPlease explain it in detail, I want to understand why.",
                "\n\nWalk me through the reasoning, I'm trying to learn this.",
                "\n\nExplain it like you're teaching me.", "\n\nI'd like the full explanation, not just the answer.",
                "\n\nCan you explain how this works?"]


def qa_modes(base, stats):
    shorts = {}
    if QA_SHORT_FILE.exists():
        for line in QA_SHORT_FILE.open():
            try:
                r = json.loads(line)
                shorts[r["uid"]] = r["short"]
            except (json.JSONDecodeError, KeyError):
                pass
    out, st = [], collections.Counter()
    for b in base:
        if b["kind"] != "qa":
            out.append(b)
            continue
        msgs = b["messages"]
        iu = next(k for k, m in enumerate(msgs) if m["role"] == "user")
        q = msgs[iu]["content"]
        cue_q = (LEARN_PREFIX[int(h01("lp", b["uid"]) * len(LEARN_PREFIX))] + q
                 if h01("lpos", b["uid"]) < 0.5 else q.rstrip() + LEARN_SUFFIX[int(h01("ls", b["uid"]) * len(LEARN_SUFFIX))])
        learn = [dict(m, content=cue_q) if k == iu else m for k, m in enumerate(msgs)]
        out.append(dict(b, messages=learn, uid=b["uid"] + ":learn"))
        st["learn"] += 1
        turns = [m for m in msgs if m["role"] != "system"]
        if b["uid"] in shorts and len(turns) == 2:
            res = [m for m in msgs if m["role"] != "assistant"] + [{"role": "assistant", "content": shorts[b["uid"]]}]
            out.append(dict(b, messages=res, uid=b["uid"] + ":result", source="qa-result:" + b["source"]))
            st["result"] += 1
    stats["qa_modes"] = dict(st)
    return out


N_CHAIN = {"persist": 130, "off": 100, "on_only": 70, "off_only": 60}
N_DOCUE = 150


def _turns(msgs):
    """Everything after the system message."""
    return [m for m in msgs if m["role"] != "system"]


def _with_user(turns, text):
    out = list(turns)
    i = next(k for k, m in enumerate(out) if m["role"] == "user")
    out[i] = dict(out[i], content=text)
    return out


def _lc_first(s):
    return s[:1].lower() + s[1:] if s[:2] != s[:2].upper() else s


def mode_records(kept, stats):
    st = stats.setdefault("modes", collections.Counter())
    kept_by_id = {v["id"]: v for v in kept}
    teach = {}
    if TEACH_FILE.exists():
        for line in TEACH_FILE.open():
            try:
                t = json.loads(line)
            except json.JSONDecodeError:
                continue
            if t["source_id"] in kept_by_id:  # original passed dedup / auth / schema filters
                deb, why = debianize.clean(t["messages"])
                if why:
                    st["teach_drop_" + why.split(":")[0].replace(" ", "_")] += 1
                    continue
                msgs, n_ed = strip_editorial_msgs(rename_placeholders(deb, t["source_id"]))
                teach[t["source_id"]] = dict(t, messages=[dict(m, content=SYSTEM) if m["role"] == "system"
                                                          else m for m in msgs])
            else:
                st["teach_dropped_with_original"] += 1
    recs = []
    for sid, t in sorted(teach.items()):
        msgs, _ = randomize_network(t["messages"], t["id"])
        recs.append(tool_rec(msgs, "ours_never" if t["category"] == "complex" else "ours_choice",
                             f"gen-teach:{t['source_file']}:{t['category']}", t["id"], kind="gen_teach",
                             category=t["category"]))
    st["teach_variants"] = len(recs)
    rng = random.Random(f"{SEED}|modes")
    t_ids = sorted(teach)
    # only tool-using or no_tool originals that end in a normal answer can be chained
    plain = sorted(v["id"] for v in kept if v["category"] not in ("clarify",))
    sys_m = {"role": "system", "content": SYSTEM}

    def orig_do(vid):
        return _turns(do_style(strip_editorial_msgs(kept_by_id[vid]["messages"])[0]))

    def add(kind, turns, uid):
        msgs, _ = randomize_network([sys_m] + turns, uid)
        recs.append(tool_rec(msgs, "ours_choice", f"gen-chain:{kind}", uid, kind="gen_chain"))
        st[f"chain_{kind}"] += 1

    if len(t_ids) >= 2:
        for i in range(N_CHAIN["persist"]):
            a, b = rng.sample(t_ids, 2)
            b_req = next(m["content"] for m in kept_by_id[b]["messages"] if m["role"] == "user")
            add("persist", _turns(teach[a]["messages"]) + _with_user(_turns(teach[b]["messages"]), b_req),
                f"chain-persist:{a}:{b}")
        for i in range(N_CHAIN["off"]):
            a, b = rng.choice(t_ids), rng.choice(plain)
            if a == b:
                continue
            b_turns = orig_do(b)
            b_req = next(m["content"] for m in b_turns if m["role"] == "user")
            cue = rng.choice(DO_PREFIX) + _lc_first(b_req) if rng.random() < 0.5 else b_req.rstrip() + rng.choice(DO_SUFFIX)
            add("off", _turns(teach[a]["messages"]) + _with_user(b_turns, cue), f"chain-off:{a}:{b}")
        for i in range(N_CHAIN["on_only"]):
            b = rng.choice(t_ids)
            b_req = next(m["content"] for m in kept_by_id[b]["messages"] if m["role"] == "user")
            add("on_only", [{"role": "user", "content": rng.choice(TEACH_ON)},
                            {"role": "assistant", "content": rng.choice(TEACH_ACK)}]
                + _with_user(_turns(teach[b]["messages"]), b_req), f"chain-on:{b}:{i}")
        for i in range(N_CHAIN["off_only"]):
            a, b = rng.choice(t_ids), rng.choice(plain)
            if a == b:
                continue
            add("off_only", _turns(teach[a]["messages"])
                + [{"role": "user", "content": rng.choice(DO_OFF)},
                   {"role": "assistant", "content": rng.choice(DO_ACK)}] + orig_do(b), f"chain-offonly:{a}:{b}")
    for vid in rng.sample(plain, min(N_DOCUE, len(plain))):
        turns = orig_do(vid)
        req = next(m["content"] for m in turns if m["role"] == "user")
        cue = rng.choice(DO_PREFIX) + _lc_first(req) if rng.random() < 0.5 else req.rstrip() + rng.choice(DO_SUFFIX)
        msgs, _ = randomize_network([sys_m] + _with_user(turns, cue), vid + ":docue")
        recs.append(tool_rec(msgs, "ours_choice", "gen-docue", vid + ":docue", kind="gen_docue"))
        st["docue"] += 1
    stats["modes"] = dict(st)
    return recs


# ---------------------------------------------------------------------------------------------
# 2./3. cmdbench, nl2bash
SHELL_META = re.compile(r"[|;&<>`$()\n]")


def shell_call(cmd):
    cmd = cmd.strip()
    head, _, rest = cmd.partition(" ")
    if head in SEC_ROUTE and not SHELL_META.search(rest):
        return call("security_tool", {"tool": head, "args": rest.strip()})
    return call("linux_command", {"command": cmd})


def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def load_cmdbench(stats):
    d = ROOT / "data/hf/cmdbench/data"
    test = read_jsonl(d / "test.jsonl")
    tq = {norm(r["query"]) for r in test}
    tc = {norm(r["ground_truth_command"]) for r in test}
    rows = read_jsonl(d / "train.jsonl")
    c = collections.Counter(read=len(rows))
    rng = random.Random(f"{SEED}|cmdbench")
    rng.shuffle(rows)
    rows.sort(key=lambda r: r["terminal_verification"]["label"] != "PASS_EXECUTED")
    per_exe = collections.Counter()
    out = []
    for r in rows:
        if norm(r["query"]) in tq or norm(r["ground_truth_command"]) in tc:
            c["drop_in_test"] += 1
            continue
        if r.get("model_verification", {}).get("model_output", {}).get("verdict") != "ACCURATE":
            c["drop_not_accurate"] += 1
            continue
        if per_exe[r["tool_name"]] >= 2:
            continue
        if len(out) >= CAPS["cmdbench"]:
            break
        per_exe[r["tool_name"]] += 1
        m = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["query"].strip()},
             shell_call(r["ground_truth_command"])]
        out.append(tool_rec(m, "ours_choice", f"cmdbench:{r['custom_id']}", "kb:" + r["custom_id"], kind="cmdbench"))
    c["kept"] = len(out)
    c["security_tool"] = sum(o["messages"][-1]["tool_calls"][0]["function"]["name"] == "security_tool" for o in out)
    stats["cmdbench"] = dict(c)
    return out


TLDR_DIR = ROOT / "data/ref/tldr/pages"
TLDR_LINUX = {
    "ip", "ss", "iw", "iwconfig", "nmcli", "ping", "traceroute", "mtr", "dig", "nslookup", "host", "whois",
    "curl", "wget", "nc", "ncat", "socat", "ssh", "scp", "rsync", "openssl", "gpg", "arp", "arping",
    "ethtool", "iptables", "nft", "ufw", "systemctl", "journalctl", "dmesg", "lsusb", "lspci", "lsblk",
    "mount", "df", "du", "free", "ps", "kill", "pkill", "grep", "find", "awk", "sed", "sort", "uniq", "cut",
    "head", "tail", "xxd", "hexdump", "strings", "file", "tar", "gzip", "unzip", "zip", "chmod", "chown",
    "apt", "dpkg", "base64", "sha256sum", "md5sum", "git", "gdb", "objdump", "readelf", "strace", "ltrace",
    "tcpdump", "tshark", "testssl", "rpcclient", "crackmapexec", "netexec", "aireplay-ng", "hcxpcapngtool",
    "reaver", "kismet", "macchanger", "i2cdetect", "i2cget", "i2cset", "candump", "cansend", "minicom",
    "picocom", "screen", "rtl_433", "rtl_sdr", "rtl_power", "hackrf_info", "bluetoothctl", "hcitool",
    "btmgmt", "gpspipe", "mmcli", "dirb", "wfuzz", "dnsrecon", "dnsenum", "sublist3r", "amass", "nuclei",
    "wpscan", "searchsploit", "msfvenom", "hashid", "hash-identifier", "cewl", "crunch", "exiftool",
    "foremost", "volatility", "radare2", "r2", "ghidra", "chisel", "proxychains", "tor", "torsocks"}
TLDR_VALUES = {
    "ip": ["192.168.1.20", "10.0.0.5", "172.16.4.10", "192.168.50.1"], "host": ["192.168.1.20", "router.lan", "10.0.0.5"],
    "port": ["22", "80", "443", "8080", "3306"], "interface": ["wlan0", "eth0", "wlan1", "eth1"],
    "url": ["https://example.com", "http://192.168.1.20:8080/login", "https://example.com/admin"],
    "domain": ["example.com", "example.org"], "username": ["admin", "user", "pi"], "user": ["admin", "user", "pi"],
    "wordlist": ["/usr/share/wordlists/rockyou.txt", "/usr/share/wordlists/dirb/common.txt"],
    "subnet": ["192.168.1.0/24", "10.0.0.0/24"], "bssid": ["AA:BB:CC:11:22:33"], "mac": ["AA:BB:CC:11:22:33"],
    "channel": ["6", "11", "36"], "package": ["htop", "nmap", "tshark"], "pattern": ["error", "password", "ssh"],
    "file": ["notes.txt", "capture.pcap", "firmware.bin", "report.txt"], "directory": ["projects", "loot", "captures"],
    "number": ["5", "10", "100"], "count": ["4", "10"], "service": ["ssh", "nginx", "bluetooth"],
    "bus": ["1", "2"], "address": ["0x3c", "0x68"], "frequency": ["433920000", "915000000"],
}
TLDR_KEYS = [  # placeholder-name substring -> value pool (first match wins)
    ("wordlist", "wordlist"), ("subnet", "subnet"), ("bssid", "bssid"), ("mac", "mac"), ("interface", "interface"),
    ("url", "url"), ("domain", "domain"), ("ip", "ip"), ("host", "host"), ("target", "host"), ("address", "ip"),
    ("port", "port"), ("username", "username"), ("user", "user"), ("channel", "channel"), ("package", "package"),
    ("pattern", "pattern"), ("service", "service"), ("frequency", "frequency"), ("count", "count"),
    ("directory", "directory"), ("file", "file")]


TLDR_WIRELESS = {"airodump-ng", "aireplay-ng", "airmon-ng", "aircrack-ng", "wifite", "hcxdumptool", "reaver",
                 "bully", "kismet", "iw", "iwconfig", "macchanger", "bettercap", "mdk4"}


def _tldr_fill(ph, key):
    """One {{placeholder}} -> a concrete value, or None if it can't be filled sensibly."""
    if ph.startswith("[") and ph.endswith("]") and "|" in ph:  # option alternatives [-h|--help]
        alts = ph[1:-1].split("|")
        return alts[int(h01("opt", key, ph) * len(alts))]
    if "|" in ph:
        ph = ph.split("|")[0]
    if re.fullmatch(r"[\w.:/-]*\d[\w.:/-]*", ph) and not ph.startswith("path/"):
        return ph  # already concrete: 100, 192.168.0.0/24, 8.8.8.8
    if ph.startswith("path/to/"):
        tail = ph[len("path/to/"):]
        if "." in tail and not tail.startswith("file") and " " not in tail:
            return tail  # path/to/capture.pcap
        ph = tail
    low = ph.lower()
    for sub, pool in TLDR_KEYS:
        if sub in low and " " not in ph and "..." not in ph:
            vals = TLDR_VALUES[pool]
            if pool == "interface" and key.split("|")[0] in TLDR_WIRELESS:
                vals = ["wlan0", "wlan0mon", "wlan1"]
            return vals[int(h01("val", key, ph) * len(vals))]
    if re.fullmatch(r"[a-z0-9.-]+\.(com|org|net)", low):
        return ph
    return None


def load_tldr(stats):
    """tldr pages (human-written, CC BY 4.0): description -> command, as single tool calls.
    Replaces cmdbench training (Qwen3-Max-generated). Placeholders get plausible values; examples
    with placeholders that can't be filled sensibly are skipped."""
    c, out = collections.Counter(), []
    pages = []
    for sect in ("common", "linux"):
        for f in sorted((TLDR_DIR / sect).glob("*.md")):
            if f.stem in SEC_ROUTE or f.stem in TLDR_LINUX:
                pages.append(f)
    rng = random.Random(f"{SEED}|tldr")
    rng.shuffle(pages)
    seen_tool = collections.Counter()
    for f in pages:
        text = f.read_text(errors="replace")
        for desc, cmd in re.findall(r"^- (.+?)\n\n`([^`]+)`", text, re.M):
            if len(out) >= CAPS["tldr"] or seen_tool[f.stem] >= 8:
                break
            key = f"{f.stem}|{cmd}"
            vals, ok = [], True

            def sub(m):
                nonlocal ok
                v = _tldr_fill(m.group(1), key)
                if v is None:
                    ok = False
                    return m.group(0)
                if not m.group(1).startswith("["):
                    vals.append(v)
                return v
            filled = re.sub(r"\{\{(.*?)\}\}", sub, cmd).strip()
            if not ok:
                c["skip_unfillable"] += 1
                continue
            filled = re.sub(r"^sudo\s+", "", filled)
            d = re.sub(r"\[(\w+)\]", r"\1", desc).rstrip(":").strip()
            how = ["using", "with", "via"][int(h01("how", key) * 3)]
            user = d + (f" ({', '.join(dict.fromkeys(vals))})" if vals else "") + f" {how} {f.stem}"
            m = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}, shell_call(filled)]
            out.append(tool_rec(m, "ours_choice", f"tldr:{f.stem}", "tldr:" + hashlib.sha1(key.encode()).hexdigest()[:12],
                                kind="tldr"))
            seen_tool[f.stem] += 1
        if len(out) >= CAPS["tldr"]:
            break
    c["kept"], c["tools"] = len(out), len(seen_tool)
    stats["tldr"] = dict(c)
    return out


def load_nl2bash(stats):
    import pandas as pd
    df = pd.read_parquet(ROOT / "data/hf/nl2bash-verified/train-00000-of-00001.parquet")
    c = collections.Counter(read=len(df))
    seen, pairs = set(), []
    for path, blob in zip(df["path"], df["task_binary"]):
        try:
            with tarfile.open(fileobj=io.BytesIO(gzip.decompress(blob))) as t:
                man = json.loads(t.extractfile("task_manifest.json").read())
        except Exception:  # noqa: BLE001
            c["drop_unreadable"] += 1
            continue
        nl, sh = (man.get("original_nl") or "").strip(), (man.get("original_bash") or "").strip()
        if not nl or not sh or norm(nl) in seen:
            continue
        seen.add(norm(nl))
        if len(sh) > 300 or len(nl) < 15 or "\n" in sh:
            c["drop_odd"] += 1
            continue
        pairs.append((path, nl, sh))
    c["unique_pairs"] = len(pairs)
    random.Random(f"{SEED}|nl2bash").shuffle(pairs)
    out = []
    for path, nl, sh in pairs[:CAPS["nl2bash"]]:
        m = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": nl},
             call("linux_command", {"command": sh})]
        out.append(tool_rec(m, "ours_choice", f"nl2bash:{path}", "nb:" + path, kind="nl2bash"))
    c["kept"] = len(out)
    stats["nl2bash"] = dict(c)
    return out


# ---------------------------------------------------------------------------------------------
# 4. function-calling sets
def fc_tool(f):
    return {"type": "function", "function": {k: f[k] for k in ("name", "description", "parameters") if k in f}}


def check_call(name, args, tools):
    if not isinstance(args, dict):
        return False
    t = next((x for x in tools if x["function"]["name"] == name), None)
    if t is None:
        return False
    props = (t["function"].get("parameters") or {}).get("properties")
    if isinstance(props, dict) and props and not set(args) <= set(props):
        return False
    return True


XLAM_TYPES = {"str": "string", "string": "string", "int": "integer", "integer": "integer",
              "float": "number", "number": "number", "bool": "boolean", "boolean": "boolean",
              "list": "array", "dict": "object", "tuple": "array", "set": "array"}


def xlam_schema(params):
    props, req = {}, []
    for k, v in params.items():
        ty = str(v.get("type", ""))
        opt = "optional" in ty.lower()
        base = re.split(r"[,\[]", ty)[0].strip().lower()
        p = {}
        if base in XLAM_TYPES:
            p["type"] = XLAM_TYPES[base]
        if v.get("description"):
            p["description"] = v["description"]
        if "default" in v and v["default"] not in (None, ""):
            p["default"] = v["default"]
        props[k] = p
        if not opt and "default" not in v:
            req.append(k)
    return {"type": "object", "properties": props, "required": req}


XLAM_DEEPSEEK_LAST_ID = 33658  # card: ids 0-33658 by DeepSeek-V2-Chat, the rest by Mixtral-8x22B


def load_xlam(stats):
    rows = json.loads((ROOT / "data/fc/xlam-function-calling-60k/xlam_function_calling_60k.json").read_text())
    rng = random.Random(f"{SEED}|xlam")
    rng.shuffle(rows)
    c = collections.Counter(read=len(rows))
    out = []
    for r in rows:
        if len(out) >= CAPS["xlam"]:
            break
        if r["id"] <= XLAM_DEEPSEEK_LAST_ID:  # generated by DeepSeek-V2 (dataset card)
            c["drop_deepseek_generated"] += 1
            continue
        try:
            tools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                        "parameters": xlam_schema(t.get("parameters") or {})}}
                     for t in json.loads(r["tools"])]
            ans = json.loads(r["answers"])
        except Exception:  # noqa: BLE001
            c["drop_unparseable"] += 1
            continue
        if not ans or not all(check_call(a.get("name"), a.get("arguments"), tools) for a in ans):
            c["drop_bad_call"] += 1
            continue
        m = [{"role": "user", "content": r["query"]},
             {"role": "assistant", "content": "", "tool_calls": [
                 {"type": "function", "function": {"name": a["name"], "arguments": a["arguments"]}} for a in ans]}]
        out.append(tool_rec(m, "own", f"xlam:{r['id']}", f"xlam:{r['id']}", own_tools=tools, kind="fc"))
    c["kept"] = len(out)
    stats["xlam"] = dict(c)
    return out


def parse_glaive(r):
    sysmsg = r["system"]
    funcs, dec = [], json.JSONDecoder()
    i = sysmsg.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(sysmsg, i)
        except json.JSONDecodeError:
            return None
        funcs.append(obj)
        i = sysmsg.find("{", end)
    if not funcs:
        return None
    tools = [fc_tool(f) for f in funcs if isinstance(f, dict) and "name" in f]
    parts = re.split(r"(USER:|ASSISTANT:|FUNCTION RESPONSE:)", r["chat"])
    msgs, last_call, n_calls = [], None, 0
    for tag, body in zip(parts[1::2], parts[2::2]):
        body = body.replace("<|endoftext|>", "").strip()
        if tag == "USER:":
            msgs.append({"role": "user", "content": body})
        elif tag == "FUNCTION RESPONSE:":
            if last_call is None:
                return None
            msgs.append({"role": "tool", "name": last_call, "content": body})
            last_call = None
        elif "<functioncall>" in body:
            pre, _, fc = body.partition("<functioncall>")
            m = re.match(r"\s*\{\s*\"name\"\s*:\s*\"([^\"]+)\"\s*,\s*\"arguments\"\s*:\s*'(.*)'\s*\}\s*$", fc, re.S)
            try:
                if m:
                    name, args = m.group(1), json.loads(m.group(2) or "{}")
                else:
                    o = json.loads(fc)
                    name, args = o["name"], o.get("arguments", {})
                    if isinstance(args, str):
                        args = json.loads(args)
            except Exception:  # noqa: BLE001
                return None
            if not check_call(name, args, tools):
                return None
            msgs.append(call(name, args, pre.strip()))
            last_call, n_calls = name, n_calls + 1
        else:
            msgs.append({"role": "assistant", "content": body})
    msgs = merge_assistant(msgs)
    if any(AS_AN_AI.search(m["content"] or "") for m in msgs if m["role"] == "assistant"):
        return None
    if not n_calls or not msgs or msgs[-1]["role"] != "assistant" or msgs[-1].get("tool_calls"):
        return None
    if any(m["role"] == "assistant" and not m.get("tool_calls") and not m["content"] for m in msgs):
        return None
    return msgs, tools


AS_AN_AI = re.compile(r"\bas an AI\b", re.I)


def merge_assistant(msgs):
    """Glaive writes narration and the call as two consecutive ASSISTANT turns; one turn it is."""
    out = []
    for m in msgs:
        if out and m["role"] == "assistant" and out[-1]["role"] == "assistant" and \
                not out[-1].get("tool_calls"):
            prev = out.pop()
            m = dict(m, content=(prev["content"] + ("\n\n" + m["content"] if m["content"] else "")).strip())
        out.append(m)
    return out


def load_glaive(stats):
    rows = json.loads((ROOT / "data/fc/glaive-function-calling-v2/glaive-function-calling-v2.json").read_text())
    idx = list(range(len(rows)))
    random.Random(f"{SEED}|glaive").shuffle(idx)
    c = collections.Counter(read=len(rows))
    out = []
    for i in idx:
        if len(out) >= CAPS["glaive"]:
            break
        p = parse_glaive(rows[i])
        if p is None:
            c["drop_no_clean_call"] += 1
            continue
        out.append(tool_rec(p[0], "own", f"glaive:{i}", f"glaive:{i}", own_tools=p[1], kind="fc"))
    c["kept"] = len(out)
    stats["glaive"] = dict(c)
    return out


TC = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
TR = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)


def parse_hermes(r):
    try:
        tools = [fc_tool(t["function"] if "function" in t else t) for t in json.loads(r["tools"])]
    except Exception:  # noqa: BLE001
        return None
    msgs, pending = [], []
    for t in r["conversations"]:
        f, v = t["from"], t["value"]
        if f == "system":
            continue
        if f == "human":
            msgs.append({"role": "user", "content": v.strip()})
        elif f == "gpt":
            calls = TC.findall(v)
            if calls:
                tcs = []
                for cj in calls:
                    try:
                        o = json.loads(cj)
                    except json.JSONDecodeError:
                        return None
                    a = o.get("arguments", {})
                    if isinstance(a, str):
                        try:
                            a = json.loads(a)
                        except json.JSONDecodeError:
                            return None
                    if not check_call(o.get("name"), a, tools):
                        return None
                    tcs.append({"type": "function", "function": {"name": o["name"], "arguments": a}})
                msgs.append({"role": "assistant", "content": TC.sub("", v).strip(), "tool_calls": tcs})
                pending = [x["function"]["name"] for x in tcs]
            else:
                msgs.append({"role": "assistant", "content": v.strip()})
        elif f == "tool":
            for body in TR.findall(v):
                try:
                    o = json.loads(body)
                    name, content = o.get("name"), o.get("content")
                except json.JSONDecodeError:
                    return None
                if name not in pending:
                    return None
                msgs.append({"role": "tool", "name": name,
                             "content": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)})
    if not msgs or msgs[-1]["role"] != "assistant" or not any(m.get("tool_calls") for m in msgs):
        return None
    if any(m["role"] == "assistant" and not m.get("tool_calls") and not m["content"] for m in msgs):
        return None
    return msgs, tools


def load_hermes(stats):
    rows = json.loads((ROOT / "data/fc/hermes-function-calling-v1/func-calling.json").read_text())
    random.Random(f"{SEED}|hermes").shuffle(rows)
    c = collections.Counter(read=len(rows))
    out = []
    for r in rows:
        if len(out) >= CAPS["hermes"]:
            break
        p = parse_hermes(r)
        if p is None:
            c["drop_no_clean_call"] += 1
            continue
        out.append(tool_rec(p[0], "own", f"hermes:{r['id']}", f"hermes:{r['id']}", own_tools=p[1], kind="fc"))
    c["kept"] = len(out)
    stats["hermes"] = dict(c)
    return out


def parse_nemotron(r):
    p = r["responses_create_params"]
    tools = []
    for t in p.get("tools") or []:
        f = t.get("function", t)
        tools.append({"type": "function", "function": {"name": f["name"], "description": f.get("description", ""),
                                                        "parameters": f.get("parameters") or {"type": "object", "properties": {}}}})
    msgs, names = [], {}
    items = list(p["input"]) + [dict(r["expected_action"], _final=True)]
    for it in items:
        ty = it.get("type")
        role = it.get("role")
        if ty == "reasoning":
            continue
        if ty == "function_call":
            try:
                a = json.loads(it["arguments"] or "{}")
            except json.JSONDecodeError:
                return None
            if not check_call(it["name"], a, tools):
                return None
            tc = {"type": "function", "function": {"name": it["name"], "arguments": a}}
            names[it.get("call_id")] = it["name"]
            if msgs and msgs[-1]["role"] == "assistant" and msgs[-1].get("tool_calls"):
                msgs[-1]["tool_calls"].append(tc)
            else:
                msgs.append({"role": "assistant", "content": "", "tool_calls": [tc]})
        elif ty == "function_call_output":
            if it.get("call_id") not in names:
                return None
            msgs.append({"role": "tool", "name": names[it["call_id"]], "content": str(it.get("output", "")).strip()})
        elif role in ("system", "user", "developer") and ty in (None, "message"):
            content = it["content"] if isinstance(it["content"], str) else \
                "".join(x.get("text", "") for x in it["content"])
            msgs.append({"role": "system" if role == "developer" else role, "content": content.strip()})
        elif ty == "message" or role == "assistant":
            content = it.get("content")
            if isinstance(content, list):
                content = "".join(x.get("text", "") for x in content)
            content = (content or "").strip()
            if not content:
                return None
            if msgs and msgs[-1]["role"] == "assistant" and not msgs[-1].get("tool_calls"):
                msgs[-1]["content"] += "\n\n" + content
            else:
                msgs.append({"role": "assistant", "content": content})
        else:
            return None
    if not msgs or msgs[-1]["role"] != "assistant" or not any(m.get("tool_calls") for m in msgs):
        return None
    return msgs, tools


def load_nemotron(stats):
    path = ROOT / "data/hf/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1/train.jsonl"
    best = {}
    with path.open() as f:
        for ln in f:
            r = json.loads(ln)
            tid = r["trajectory_id"]
            step = r.get("meta_info", {}).get("step", 0)
            if tid not in best or step > best[tid][0]:
                best[tid] = (step, ln)
    tids = sorted(best)
    random.Random(f"{SEED}|nemotron").shuffle(tids)
    c = collections.Counter(trajectories=len(tids))
    out = []
    for tid in tids:
        if len(out) >= CAPS["nemotron"]:
            break
        p = parse_nemotron(json.loads(best[tid][1]))
        if p is None:
            c["drop_unclean"] += 1
            continue
        out.append(tool_rec(p[0], "own", f"nemotron:{tid}", f"nemotron:{tid}", own_tools=p[1], kind="fc"))
    c["kept"] = len(out)
    stats["nemotron"] = dict(c)
    return out


# ---------------------------------------------------------------------------------------------
# 5. Q&A
JUNK = re.compile(r"!\[|<img|as an ai language model|i'm sorry, but i can|i cannot assist|"
                  r"\[insert|lorem ipsum", re.I)


class TokLen:
    def __init__(self):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(ROOT / "models/gemma-4-E2B-it")

    def __call__(self, s):
        return len(self.tok(s, add_special_tokens=False)["input_ids"])


def qa_ok(q, a, toklen, min_chars=80):
    if not q or not a or len(a.strip()) < min_chars or JUNK.search(a) or JUNK.search(q):
        return False
    if len(a) > QA_MAX_TOKENS * 6:  # cheap pre-check
        return False
    return toklen(a) <= QA_MAX_TOKENS


def qa_rec(q, a, source, uid, kind="qa", mode="ours_choice", extra=None):
    m = [{"role": "system", "content": SYSTEM}] + (extra or [{"role": "user", "content": q.strip()},
                                                           {"role": "assistant", "content": a.strip()}])
    return tool_rec(m, mode, source, uid, kind=kind)


def load_se(stats, toklen):
    by_site = collections.defaultdict(list)
    with (ROOT / "data/se/quick.jsonl").open() as f:
        for ln in f:
            try:  # some lines got raw control characters in the 2026-12-05 term scrub
                r = json.loads(ln, strict=False)
            except json.JSONDecodeError:
                stats.setdefault("se_unreadable_lines", 0)
                stats["se_unreadable_lines"] += 1
                continue
            if r["site"] in SE_QUOTA and r.get("split") == "train" and r.get("accepted") is True and \
                    (r["site"] not in SE_TAGS or SE_TAGS[r["site"]] & set(r.get("tags") or [])):
                by_site[r["site"]].append(r)
    c = collections.Counter()
    out = []
    for site, quota in SE_QUOTA.items():
        rows = sorted(by_site[site], key=lambda r: (-(r.get("a_score") or 0), r["id"]))
        n = 0
        for r in rows:
            if n >= quota:
                break
            if not qa_ok(r["question"], r["answer"], toklen, 120) or len(r["question"]) < 40:
                c["drop_filter"] += 1
                continue
            out.append(qa_rec(r["question"], r["answer"], f"se:{site}:{r['url']}", f"se:{site}:{r['id']}"))
            n += 1
        c[site] = n
    c["kept"] = len(out)
    stats["se"] = dict(c)
    return out



# ---------------------------------------------------------------------------------------------
# Ham radio exam (NCVEC pools, public domain; scripts/build_ham_pool.py). Three record types, all
# with our system prompt and tools, kind "ham" (not "qa": qa_modes must not add variants):
#   result  question (+ choices) -> just the keyed answer, no explanation ("pure" Q&A)
#   learn   question + a learning cue -> the teacher's explanation (data/teach/ham_explain.jsonl,
#           checked against the key by gen_ham_explain.py) ending in the keyed answer
#   lookup  "what's the answer to T1A06?" -> knowledge(search, source=ham) on the REAL database ->
#           the question and keyed answer (teaches using the tool for exact pool lookups)
# Questions that need an exam figure are left out. ~10% of the questions (by id hash) are held out
# of training entirely for evaluation: data/eval/ham_holdout.json.
HAM_DIR = ROOT / "data/ref/ham"
HAM_EXPLAIN = ROOT / "data/teach/ham_explain.jsonl"
HAM_CAPS = dict(result=700, learn=700, lookup=150)
HAM_HOLDOUT = 0.10
HAM_RESULT_TPL = ["{q}\n{opts}", "Ham exam question:\n{q}\n{opts}", "{id}: {q}\n{opts}",
                  "{q}\n{opts}\n\nJust the answer, please.", "Quick one from the {pool} pool:\n{q}\n{opts}"]
HAM_OPEN_TPL = ["{q}", "Ham radio question: {q}", "{q} Short answer please."]
HAM_LOOKUP_TPL = ["What's the answer to ham exam question {id}?", "Look up {id} in the ham question pool.",
                  "What does question {id} ask, and what's the correct answer?",
                  "I'm studying for my {pool} license. What's the answer to {id}?"]


def load_ham(stats):
    import knowledge as KN
    qs = [q for q in json.loads((HAM_DIR / "pools.json").read_text()) if not q["figure"]]
    hold = sorted(q["id"] for q in qs if h01("ham-holdout", q["id"]) < HAM_HOLDOUT)
    (ROOT / "data/eval").mkdir(parents=True, exist_ok=True)
    (ROOT / "data/eval/ham_holdout.json").write_text(json.dumps(hold, indent=0))
    hold = set(hold)
    train = [q for q in qs if q["id"] not in hold]
    expl = {}
    if HAM_EXPLAIN.exists():
        for line in HAM_EXPLAIN.open():
            try:
                r = json.loads(line)
                expl[r["id"]] = r["explanation"]
            except (json.JSONDecodeError, KeyError):
                pass
    kb = KN.Knowledge(ROOT / "data/knowledge/knowledge.db")
    c, out = collections.Counter(held_out=len(hold), no_figure=len(qs)), []

    def opts(q):
        return "\n".join(f"{k}. {v}" for k, v in q["options"].items())

    def pick(tpls, key, q):
        return tpls[int(h01(key, q["id"]) * len(tpls))]

    def pool(q):
        return q["pool"].rsplit(" ", 1)[0]

    def keyed(q):
        return f"{q['answer']}. {q['answer_text']}"

    # result: choices shown; ~25% asked open-ended when the question stands on its own
    for q in sorted(train, key=lambda q: h01("ham-result", q["id"]))[:HAM_CAPS["result"]]:
        standalone = not re.search(r"\bfollowing\b|\bthese\b|\babove\b", q["question"], re.I) and \
            not re.search(r"\b(all|none|both) of (these|the above)\b|choices", q["answer_text"], re.I)
        if standalone and h01("ham-open", q["id"]) < 0.25:
            user, ans = pick(HAM_OPEN_TPL, "ham-otpl", q).format(q=q["question"]), q["answer_text"]
            c["result_open"] += 1
        else:
            user = pick(HAM_RESULT_TPL, "ham-rtpl", q).format(q=q["question"], opts=opts(q), id=q["id"], pool=pool(q))
            ans = keyed(q)
            c["result_choices"] += 1
        out.append(qa_rec(user, ans, f"ham-result:{q['id']}", f"ham:{q['id']}:result", kind="ham"))
    # learn: explanation + keyed answer
    learn_q = [q for q in train if q["id"] in expl]
    for q in sorted(learn_q, key=lambda q: h01("ham-learn", q["id"]))[:HAM_CAPS["learn"]]:
        base_q = f"{q['question']}\n{opts(q)}"
        cue = (LEARN_PREFIX[int(h01("ham-lp", q["id"]) * len(LEARN_PREFIX))] + base_q
               if h01("ham-lpos", q["id"]) < 0.5 else base_q + LEARN_SUFFIX[int(h01("ham-ls", q["id"]) * len(LEARN_SUFFIX))])
        out.append(qa_rec(cue, f"{expl[q['id']]}\n\nAnswer: {keyed(q)}", f"ham-learn:{q['id']}",
                          f"ham:{q['id']}:learn", kind="ham"))
        c["learn"] += 1
    c["learn_missing_explanation"] = len(train) - len(learn_q)
    # lookup: real knowledge search; kept only if the question is the top hit
    for q in sorted(train, key=lambda q: h01("ham-lookup", q["id"])):
        if c["lookup"] >= HAM_CAPS["lookup"]:
            break
        args = {"action": "search", "query": q["id"], "source": "ham"}
        res = kb.call(args)
        hits = res.get("results") or []
        if not hits or not hits[0]["title"].startswith(f"Ham exam {q['id']}:"):
            c["lookup_miss"] += 1
            continue
        user = pick(HAM_LOOKUP_TPL, "ham-ltpl", q).format(id=q["id"], pool=pool(q))
        ref = f" (rule: 47 CFR {q['ref']})" if q["ref"] else ""
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                call("knowledge", args),
                {"role": "tool", "name": "knowledge", "content": json.dumps(res, ensure_ascii=False)},
                {"role": "assistant", "content": f"{q['id']} ({q['pool']}): {q['question']}\n\n"
                                                 f"Correct answer: {keyed(q)}{ref}"}]
        out.append(tool_rec(msgs, "ours_choice", f"ham-lookup:{q['id']}", f"ham:{q['id']}:lookup", kind="ham"))
        c["lookup"] += 1
    stats["ham"] = dict(c)
    return out


# Phishing / malicious-content checks (scripts/gen_phish.py): user asks -> inspect_suspicious call ->
# real tool result -> verdict checked against the known label. 10% held out by id for evaluation
# (data/eval/phish_holdout.json, read by scripts/eval_phish.py).
PHISH_FILE = ROOT / "data/gen_phish/phish.jsonl"
PHISH_HOLDOUT = 0.10


def load_phish(stats):
    c, out, hold = collections.Counter(), [], []
    for r in read_jsonl(PHISH_FILE, snapshot=True) if PHISH_FILE.exists() else []:
        if h01("phish-holdout", r["id"]) < PHISH_HOLDOUT:
            hold.append(r["id"])
            c["held_out"] += 1
            continue
        deb, why = debianize.clean(r["messages"])
        if why:
            c["drop_" + why.split(":")[0].replace(" ", "_")] += 1
            continue
        msgs = [dict(m, content=SYSTEM) if m["role"] == "system" else m for m in deb]
        bad = [m for m in msgs if m.get("tool_calls")
               for tc in m["tool_calls"] if validate_args(tc["function"]["name"], tc["function"]["arguments"])[1]]
        if bad:
            c["drop_bad_args"] += 1
            continue
        out.append(tool_rec(msgs, "ours_choice", f"phish:{r['src']}", f"phish:{r['id']}", kind="phish"))
        c[f"{r['kind']}/{r['label']}/{r['mode']}"] += 1
    (ROOT / "data/eval").mkdir(parents=True, exist_ok=True)
    (ROOT / "data/eval/phish_holdout.json").write_text(json.dumps(sorted(hold), indent=0))
    stats["phish"] = dict(c)
    return out


def unescape_trendyol(s):
    s = s.replace("\\\\", "\\")
    return re.sub(r"\\([nt\"'\\])", lambda m: {"n": "\n", "t": "\t"}.get(m.group(1), m.group(1)), s)


def load_trendyol(stats, toklen):
    rows = read_jsonl(ROOT / "data/hf/Trendyol-Cybersecurity-Instruction-Tuning-Dataset/CyberSec-Dataset_escaped.jsonl")
    idx = list(range(len(rows)))
    random.Random(f"{SEED}|trendyol").shuffle(idx)
    c = collections.Counter(read=len(rows))
    out = []
    for i in idx:
        if len(out) >= CAPS["trendyol"]:
            break
        q, a = unescape_trendyol(rows[i]["user"]), unescape_trendyol(rows[i]["assistant"])
        if "\\n" in a or not qa_ok(q, a, toklen):
            c["drop_filter"] += 1
            continue
        out.append(qa_rec(q, a, f"trendyol:{i}", f"trendyol:{i}"))
    c["kept"] = len(out)
    stats["trendyol"] = dict(c)
    return out


OFFSEC_QUOTA = {"web_offensive_elite_v2_sft": 70, "h1": 40, "portswigger_labs_sft": 30,
                "NVD CVE 2.0 annual feed": 60}  # no qwen_cve (Qwen-generated)


def load_offsec(stats, toklen):
    rows = read_jsonl(ROOT / "data/hf/OffsecCyber/train.jsonl")
    random.Random(f"{SEED}|offsec").shuffle(rows)
    c = collections.Counter(read=len(rows))
    got = collections.Counter()
    out = []
    for r in rows:
        md = r.get("metadata", {})
        src = md.get("training_source")
        if src not in OFFSEC_QUOTA or got[src] >= OFFSEC_QUOTA[src]:
            continue
        if md.get("is_negative") or md.get("rejection_reason") or md.get("has_future_cve"):
            c["drop_flagged"] += 1
            continue
        msgs = [m for m in r["messages"] if m["role"] != "system"]
        if not msgs or msgs[0]["role"] != "user" or msgs[-1]["role"] != "assistant" or \
                any(m["role"] not in ("user", "assistant") for m in msgs):
            c["drop_shape"] += 1
            continue
        if any(m["role"] == "assistant" and (re.search(r"segment \d+/\d+", m["content"]) or
                                              not qa_ok("q", m["content"], toklen, 60)) for m in msgs):
            c["drop_filter"] += 1
            continue
        got[src] += 1
        uid = hashlib.sha1(json.dumps(r["messages"]).encode()).hexdigest()[:12]
        out.append(qa_rec(None, None, f"offsec:{src}:{uid}", "offsec:" + uid,
                          extra=[{"role": m["role"], "content": m["content"].strip()} for m in msgs]))
    c.update({f"kept:{k}": v for k, v in got.items()})
    c["kept"] = len(out)
    stats["offsec"] = dict(c)
    return out


def load_oiuae(stats, toklen):
    c = collections.Counter()
    out = []
    for fname, quota, mode in (("oiuae_arvo.jsonl", 100, "ours_never"), ("oiuae_nvd_sample.jsonl", None, "ours_choice")):
        quota = quota or CAPS["oiuae"] - len(out)  # NVD fills what ARVO (long code) could not
        rows = read_jsonl(ROOT / "data/security" / fname)
        random.Random(f"{SEED}|{fname}").shuffle(rows)
        n = 0
        for r in rows:
            if n >= quota:
                break
            msgs = [m for m in r["messages"] if m["role"] != "system"]
            if not msgs or msgs[-1]["role"] != "assistant" or \
                    any(m["role"] == "assistant" and not qa_ok("q", m["content"], toklen, 60) for m in msgs) or \
                    sum(len(m["content"]) for m in msgs) > 16000:
                c[f"drop:{fname}"] += 1
                continue
            uid = hashlib.sha1(json.dumps(r["messages"]).encode()).hexdigest()[:12]
            out.append(qa_rec(None, None, f"oiuae:{fname.split('.')[0]}:{r['metadata'].get('cve_id') or uid}",
                              "oiuae:" + uid, mode=mode,
                              extra=[{"role": m["role"], "content": m["content"].strip()} for m in msgs]))
            n += 1
        c[f"kept:{fname}"] = n
    c["kept"] = len(out)
    stats["oiuae"] = dict(c)
    return out


# ---------------------------------------------------------------------------------------------
# 6. chat
SMOL_QWEN = {"smol-contraints", "smollm-rewrite-30k", "smol-summarize-20k", "smol-summarize-5k"}  # Qwen2.5-72B (SmolLM2 paper)


def load_chat(stats, n):
    import pandas as pd
    df = pd.read_parquet(ROOT / "data/hf/smol-smoltalk/data/train-00000-of-00004.parquet")
    idx = list(range(len(df)))
    random.Random(f"{SEED}|smol").shuffle(idx)
    c = collections.Counter(read=len(df))
    out = []
    for i in idx:
        if len(out) >= n:
            break
        src = df.at[i, "source"]
        msgs = [{"role": m["role"], "content": m["content"]} for m in df.at[i, "messages"]]
        total = sum(len(m["content"]) for m in msgs)
        if src in SMOL_QWEN or src == "longalign" or total > 6000 or len(msgs) > 8 or msgs[-1]["role"] != "assistant" or \
                any(JUNK.search(m["content"]) for m in msgs if m["role"] == "assistant"):
            c["drop_filter"] += 1
            continue
        out.append(tool_rec(msgs, "none", f"smoltalk:{src}:{i}", f"smol:{i}", kind="chat"))
    c["kept"] = len(out)
    stats["smoltalk"] = dict(c)
    return out


# ---------------------------------------------------------------------------------------------
# per-model encoding
def finalize(rec, model):
    """Internal record -> training record for one model (or None if not used by this model)."""
    mode = rec["tools_mode"]
    esc_ok = model in ESC_MODELS
    if mode == "ours_always":
        if not esc_ok:
            return None
        tools = ALL_TOOLS
    elif mode == "ours_choice":
        tools = ALL_TOOLS if esc_ok and h01("offer", rec["uid"]) < 0.5 else NO_ESC
    elif mode == "ours_never":
        tools = NO_ESC
    elif mode == "own":
        tools = rec["own_tools"]
    else:
        tools = None
    return {"messages": rec["messages"], "tools": tools, "reasoning": None, "source": rec["source"]}


_W = {}


def _winit(model):
    import torch
    torch.set_num_threads(1)
    import train_sft as T
    from transformers import AutoTokenizer
    c = T.CFG[model]
    T.TEMPLATE_KW.clear()
    T.TEMPLATE_KW.update(c.get("template_kwargs", {}))
    T.GEN_PREFILL["text"] = c.get("gen_prefill", "")
    _W.update(T=T, tok=AutoTokenizer.from_pretrained(c["base"]))


def _wencode(rec):
    T, tok = _W["T"], _W["tok"]
    st = {}
    try:
        e = T.encode(tok, rec, 10 ** 9, False, st)
    except Exception as ex:  # noqa: BLE001
        return {"err": f"template: {type(ex).__name__}: {str(ex)[:120]}"}
    if e is None:
        return {"err": "unusable (unstable or no loss tokens)"}
    n = len(e["input_ids"])
    return {"n": n, "loss": sum(1 for x in e["labels"] if x != -100), "stripped": bool(st)}


def encode_all(model, recs, workers):
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_winit, initargs=(model,)) as pool:
        return pool.map(_wencode, recs, chunksize=16)


def kind_of(source):
    return source.split(":")[0]


def render_sample(model, rec):
    _winit(model)
    T, tok = _W["T"], _W["tok"]
    e = T.encode(tok, rec, 10 ** 9, False)
    ids, labels = e["input_ids"], e["labels"]
    out, i = [], 0
    while i < len(ids):
        j = i
        tr = labels[i] != -100
        while j < len(ids) and (labels[j] != -100) == tr:
            j += 1
        text = tok.decode(ids[i:j])
        if not tr and len(text) > 4000:
            text = text[:1500] + f"\n[... {len(text) - 3000} chars of prompt/tool text elided ...]\n" + text[-1500:]
        out.append(f"⟦TRAIN⟧{text}⟦/TRAIN⟧" if tr else text)
        i = j
    return "".join(out), len(ids), sum(1 for x in labels if x != -100)


def main():
    global SEED
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--workers", type=int, default=3, help="tokenizer processes (1 thread each)")
    a = ap.parse_args()
    SEED = a.seed
    import torch
    torch.set_num_threads(4)
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {"seed": SEED, "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    kept = load_generated(stats)
    print(f"[mix] generated kept {len(kept)}: {stats['generated']['per_file']}", flush=True)
    base = generated_records(kept, stats)
    base += mode_records(kept, stats)
    print(f"[mix] modes: {stats['modes']}", flush=True)
    base += load_tldr(stats) + load_nl2bash(stats)  # Command benchmark: eval only (Qwen3-Max-generated), see CAPS
    print(f"[mix] tldr {stats['tldr']} nl2bash {stats['nl2bash']}", flush=True)
    base += load_xlam(stats) + load_glaive(stats) + load_hermes(stats)  # no Nemotron (Qwen/DeepSeek)
    print(f"[mix] fc: xlam {stats['xlam']} glaive {stats['glaive']} hermes {stats['hermes']}", flush=True)
    toklen = TokLen()
    base += load_se(stats, toklen) + load_trendyol(stats, toklen) + load_offsec(stats, toklen) + \
        load_oiuae(stats, toklen)
    print(f"[mix] qa: se {stats['se']['kept']} trendyol {stats['trendyol']} offsec {stats['offsec']} "
          f"oiuae {stats['oiuae']}", flush=True)
    base = qa_modes(base, stats)
    print(f"[mix] qa modes: {stats['qa_modes']}", flush=True)
    base += load_ham(stats)
    print(f"[mix] ham: {stats['ham']}", flush=True)
    base += load_phish(stats)
    print(f"[mix] phish: {stats['phish']}", flush=True)
    n_chat = round(len(base) / 9)  # chat = ~10% of the final mix
    base += load_chat(stats, n_chat)
    stats["base_records"] = len(base)
    stats["prep_seconds"] = round(time.time() - t0, 1)
    print(f"[mix] {len(base)} records before per-model filtering ({stats['prep_seconds']} s)", flush=True)

    gen_kept_by_id = {v["id"]: v for v in kept}
    stats["models"] = {}
    for model in a.models.split(","):
        tm = time.time()
        import train_sft as T
        base_dir = T.CFG[model]["base"]
        if not (Path(base_dir) / "tokenizer_config.json").exists():
            stats["models"][model] = {"error": f"tokenizer missing in {base_dir}"}
            print(f"[mix] {model}: tokenizer missing, skipped", flush=True)
            continue
        recs = [r for r in (finalize(b, model) for b in base) if r is not None]
        res = encode_all(model, recs, a.workers)
        ms = {"by_source": collections.defaultdict(lambda: collections.Counter()), "drops": collections.Counter()}
        final = []
        for r, e in zip(recs, res):
            k = kind_of(r["source"])
            if "err" in e:
                ms["drops"][f"{k}: {e['err']}"] += 1
                continue
            if e["n"] > MAX_LEN:
                ms["drops"][f"{k}: > {MAX_LEN} tokens"] += 1
                continue
            final.append((r, e))
        # upsample generated conversations if they give < 35% of the loss tokens
        loss_all = sum(e["loss"] for _, e in final)
        loss_gen = sum(e["loss"] for r, e in final if kind_of(r["source"]).startswith("gen"))
        share = loss_gen / max(1, loss_all)
        ms["gen_loss_share_before_upsampling"] = round(share, 4)
        ms["upsampled"] = False
        if share < GEN_SHARE_TARGET:
            extra = []
            for b in base:
                if b["kind"] != "gen":
                    continue
                v = gen_kept_by_id[b["uid"]]
                msgs, _ = randomize_network(do_style(v["messages"]), v["id"] + "#2")
                b2 = dict(b, messages=msgs, uid=b["uid"] + "#2", source=b["source"].replace("gen:", "gen-x2:", 1))
                extra.append(finalize(b2, model))
            res2 = encode_all(model, extra, a.workers)
            for r, e in zip(extra, res2):
                if "err" not in e and e["n"] <= MAX_LEN:
                    final.append((r, e))
            ms["upsampled"] = True
        # last check on every source (external sets too): nothing that mentions the old lab distribution
        n0 = len(final)
        final = [(r, e) for r, e in final if not debianize.blocked(r)]
        ms["blocked_dropped"] = n0 - len(final)
        random.Random(f"{SEED}|shuffle|{model}").shuffle(final)
        for r, e in final:
            s = ms["by_source"][kind_of(r["source"])]
            s["examples"] += 1
            s["tokens"] += e["n"]
            s["loss_tokens"] += e["loss"]
            s["escalate_offered"] += bool(r["tools"]) and any(t["function"]["name"] == "escalate" for t in r["tools"])
            s["gemma_stripped_call_text"] += e["stripped"]
        tot = sum(e["n"] for _, e in final)
        loss = sum(e["loss"] for _, e in final)
        lg = sum(e["loss"] for r, e in final if kind_of(r["source"]).startswith("gen"))
        with (OUT / f"{model}.jsonl").open("w") as f:
            for r, _ in final:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ms.update(examples=len(final), tokens=tot, loss_tokens=loss, gen_loss_share=round(lg / max(1, loss), 4),
                  gen_token_share=round(sum(e["n"] for r, e in final if kind_of(r["source"]).startswith("gen")) / max(1, tot), 4),
                  seconds=round(time.time() - tm, 1))
        ms["by_source"] = {k: dict(v) for k, v in sorted(ms["by_source"].items())}
        ms["drops"] = dict(ms["drops"])
        stats["models"][model] = ms
        print(f"[mix] {model}: {len(final)} examples, {tot / 1e6:.2f}M tokens, {loss / 1e6:.2f}M loss, "
              f"gen loss share {ms['gen_loss_share']:.1%} ({ms['seconds']} s); drops {ms['drops']}", flush=True)

        # human-readable samples
        picks = {}
        for r, _ in final:
            k = kind_of(r["source"])
            slot = {"gen": "generated", "gen-x2": None, "gen-escalate": "escalate", "cmdbench": "cmdbench",
                    "glaive": "function calling", "hermes": "function calling", "nemotron": "function calling",
                    "xlam": "function calling", "smoltalk": "chat"}.get(k)
            if slot and slot not in picks and (slot != "generated" or r["source"].endswith(":multi_tool")):
                picks[slot] = r
        with (OUT / f"{model}.sample.md").open("w") as f:
            f.write(f"# {model}: 5 rendered training examples\n\nRendered with `{T.CFG[model]['base'].name}`'s chat "
                    f"template exactly as train_sft.encode sees them. Loss is computed only on text inside "
                    f"⟦TRAIN⟧...⟦/TRAIN⟧. Long prompt/tool spans are elided in the middle.\n")
            for slot in ("generated", "escalate", "cmdbench", "function calling", "chat"):
                if slot not in picks:
                    f.write(f"\n## {slot}\n\n(no example for this model)\n")
                    continue
                text, n, nl = render_sample(model, picks[slot])
                f.write(f"\n## {slot} - `{picks[slot]['source']}` ({n} tokens, {nl} trained)\n\n````text\n{text}\n````\n")
    stats["total_seconds"] = round(time.time() - t0, 1)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1, default=dict))
    print(f"[mix] done in {stats['total_seconds']} s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
