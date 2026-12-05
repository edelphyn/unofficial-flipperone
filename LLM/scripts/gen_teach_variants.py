#!/usr/bin/env python3
"""Teach-mode variants of generated conversations (user decision 2026-12-02: v0.1 ships with a
"do" / "teach" style switch, see gen_tool_data.SYSTEM_RUNTIME).

The user switches style in the chat (gen_tool_data.SYSTEM_RUNTIME). For each selected
conversation the teacher (Inkling on --url) rewrites the user's message to add a natural learning
cue (same request; checked by embedding similarity >= SIM_MIN and a cue regex) and re-narrates
the assistant turns in teach style. Tool calls, their arguments and tool results stay byte-identical; only the text the
assistant writes changes:
  - before each tool-call turn: what it runs and why, with the exact command the user could type
  - final answer: the result, how to read the output, and how to do it yourself (key flags,
    alternatives, pitfalls); hazards/authorization explained where relevant
The teacher also sees its own saved reasoning for the original rollout, which is the "thinking"
teach mode should surface.

Checks (a variant is rejected, never patched):
  - one narration per tool-call turn, lengths in range, final answer long enough to teach
  - for security_tool / linux_command / send_to_flipper_zero turns: the narration shows the command
    (the executable / first word of the command, as actually called)
  - no invented specifics: every IPv4 address, MAC, port-like "N/tcp", and *.lab.internal host
    in the new text must already appear in the original conversation
  - no unnecessary authorization questions (gen_tool_data.asks_authorization), except in the
    "authorization" category

Output: data/teach/<name>.jsonl (outside data/gen on purpose: the dedup index treats data/gen as
the set of distinct requests, and these share their original's request), one record per variant:
  {"id": "<orig id>:teach", "source_id", "source_file", "category", "style": "teach", "messages"}
Resumable (skips ids already written). Rejects go to <name>.rejects.jsonl.

  envs/train/bin/python scripts/gen_teach_variants.py --url http://127.0.0.1:8090 --n 1300
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.argv, _argv = sys.argv[:1], sys.argv
import gen_tool_data as G  # noqa: E402
sys.argv = _argv

GEN_FILES = ["genfull.jsonl", "valfix.jsonl", "fzfix-check.jsonl", "fzfix-check2.jsonl"]  # never val150
# Share of the teach set per category (tool use is what users most want explained).
WEIGHTS = {"single_tool": 0.20, "multi_tool": 0.18, "flipper_zero": 0.16, "complex": 0.12,
           "knowledge": 0.08, "tool_error": 0.07, "no_tool": 0.08, "authorization": 0.05,
           "clarify": 0.03, "unavailable": 0.03}
CMD_TOOLS = {"security_tool", "linux_command", "send_to_flipper_zero"}
IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?:/\d{1,2})?\b")
MAC = re.compile(r"\b(?:[0-9a-f]{2}:){5}[0-9a-f]{2}\b", re.I)
PORT = re.compile(r"\b\d{1,5}/(?:tcp|udp)\b", re.I)
HOST = re.compile(r"\b[\w-]+\.lab\.internal\b", re.I)
LEARN_CUE = re.compile(r"\b(teach|explain|walk me through|learn|show me how|how (do|would|can) i|"
                       r"step by step|as you go|understand|what you'?re doing|why)\b", re.I)
SIM_MIN = 0.94  # Granite Embedding cosine, original vs rewritten request: real cue-added rewrites score 0.98-1.0,
                # a different request with a cue at most 0.939 (bge-small used 0.85)
lock = threading.Lock()
_EMB = {}


def similar(a, b):
    with lock:
        if "e" not in _EMB:
            import prompt_index
            _EMB["e"] = prompt_index.Embedder(threads=2)
        v = _EMB["e"]([a, b])
    return float(v[0] @ v[1])

PROMPT = """You are rewriting the assistant's narration in a training conversation for the Flipper One \
assistant (a pocket Debian Linux device). The user wants to LEARN, not just get results: they say so in their message.

Rules:
- First rewrite the user's message so it contains a natural request to learn, e.g. "and explain \
what you're doing", "walk me through it, I want to learn this", "teach me how to do this myself", \
"show me the commands as you go". Vary the wording and position (start, end, or woven in); keep the \
user's tone and the request itself EXACTLY the same (same target, same task, same details).
- Keep every tool call exactly as it was. You only write the text the assistant says.
- For each tool-call step, write 1-4 sentences shown BEFORE the call: what you are about to run and \
why, and the exact command the user could type themselves (in backticks), with the important flags \
explained briefly.
- Shell tools (security_tool, linux_command) and send_to_flipper_zero: show the command exactly as called.
- The other tools are assistant tools, NOT shell commands: never write their names as something to \
type (no `ble_scan ...`, `wifi_scan ...`). Say what the tool does, then give the real Linux equivalent \
from this table when it fits, adapted to the call's arguments:
{equivalents}
- Then write the final answer: the result first, then how to read the output (point to the specific \
lines/fields that matter), then a short "Do it yourself" part with the key commands, useful \
alternatives and one or two pitfalls. Explain safety/authorization only where it is relevant to the \
task. Use Markdown sparingly (short lists, backticks).
- Use ONLY facts present in the conversation below (tool results, user message). Never invent hosts, \
addresses, ports, versions or findings. If a step failed or was declined, explain what that means.
- Don't ask the user for authorization or confirmation (the device asks before hazardous actions).
- Stay accurate to Debian Linux/Flipper One/Flipper Zero usage; keep it friendly and concise for a teacher \
(the final answer roughly 120-450 words).

The original assistant's private reasoning (use it to explain your thinking, don't quote it):
{reasoning}

The conversation (tool results may be shortened here):
{convo}

There are {n_steps} tool-call steps. Return ONLY JSON:
{{"user": "<rewritten user message>", "steps": ["<narration before step 1>", ...], "final": "<final answer>"}}"""


EQUIVALENTS = {
    "net_info": "`ip -br addr`, `ip route`, `resolvectl status`",
    "wifi_scan": "`iw dev wlan0 scan` (or `nmcli dev wifi list`)",
    "ble_scan": "`bluetoothctl --timeout 15 scan on` (or `btmgmt find`)",
    "gpio_read": "`gpioget <chip> <line>` (libgpiod)",
    "gpio_write": "`gpioset <chip> <line>=1` (libgpiod)",
    "uart_transfer": "`picocom -b 115200 /dev/ttyS<n>` (or `screen /dev/ttyS<n> 115200`)",
    "i2c_transfer": "`i2cdetect -y <bus>`, `i2cget -y <bus> <addr> <reg>`, `i2cset -y <bus> <addr> <reg> <val>`",
    "spi_transfer": "`spidev_test -D /dev/spidev<bus>.0 -p <hex>`",
    "can_send": "`cansend can0 <id>#<data>` (can-utils)",
    "can_dump": "`candump can0` (can-utils; bring the bus up first with `ip link set can0 up type can bitrate 500000`)",
    "modules_info": "`lsusb`, `lspci`, `mmcli -L`, `SoapySDRUtil --find`",
    "cellular": "`mmcli -m 0` (status/signal), `mmcli -m 0 --simple-connect='apn=<apn>'`, `mmcli -m 0 --messaging-list-sms`",
    "gnss": "`gpspipe -w -n 10` or `cgps` (gpsd)",
    "sdr": "`SoapySDRUtil --probe`, `rtl_power -f <start>:<stop>:<bin> -i 1 -1 out.csv`, `rtl_433 -f <freq>`",
    "lora": "`meshtastic --info`, `meshtastic --nodes`, `meshtastic --sendtext \"<text>\"`",
    "knowledge": "`man <tool>`, `tldr <tool>` for the reference parts",
    "web_search": "", "fetch_url": "`curl -sL <url>`", "tool_help": "`tldr <tool>`, `<tool> --help`, `man <tool>`",
}
NON_SHELL = {k for k in EQUIVALENTS} | {"escalate"}
TOOL_AS_CMD = re.compile(r"`\s*(" + "|".join(sorted(NON_SHELL, key=len, reverse=True)) + r")\b[^`]*`")


def short(text, n=1500):
    return text if len(text) <= n else text[:n // 2] + f"\n[... {len(text) - n} chars ...]\n" + text[-n // 2:]


def render(msgs):
    out, step = [], 0
    for m in msgs:
        if m["role"] == "user":
            out.append(f"USER: {m['content']}")
        elif m["role"] == "assistant" and m.get("tool_calls"):
            step += 1
            calls = "; ".join(f"{c['function']['name']}({json.dumps(c['function']['arguments'], ensure_ascii=False)})"
                              for c in m["tool_calls"])
            out.append(f"STEP {step} (assistant calls): {calls}")
        elif m["role"] == "assistant":
            out.append(f"ORIGINAL FINAL ANSWER: {m.get('content') or ''}")
        elif m["role"] == "tool":
            out.append(f"RESULT ({m.get('name')}): {short(m.get('content') or '')}")
    return "\n\n".join(out)


def call_words(call):
    a = call["function"]["arguments"]
    a = json.loads(a) if isinstance(a, str) else a
    name = call["function"]["name"]
    if name == "security_tool":
        return [a.get("tool", "")]
    cmd = (a.get("command") or "").strip()
    first = re.split(r"[\s|;&]", cmd)[0] if cmd else ""
    return [first] if first else []


def check(orig, steps, final, category, user=None):
    orig_user = next(m["content"] for m in orig if m["role"] == "user")
    if not isinstance(user, str) or not (8 <= len(user) <= len(orig_user) + 300):
        return "user message missing/too long"
    if not LEARN_CUE.search(user):
        return "user message has no learning cue"
    if (sim := similar(orig_user, user)) < SIM_MIN:
        return f"user request changed (similarity {sim:.2f})"
    calls = [m for m in orig if m["role"] == "assistant" and m.get("tool_calls")]
    if not isinstance(steps, list) or len(steps) != len(calls):
        return f"steps {len(steps) if isinstance(steps, list) else '?'} != calls {len(calls)}"
    if not isinstance(final, str) or not (300 <= len(final) <= 4000):
        return f"final length {len(final) if isinstance(final, str) else '?'}"
    for s, m in zip(steps, calls):
        if not isinstance(s, str) or not (15 <= len(s) <= 900):
            return "step length"
        for c in m["tool_calls"]:
            if c["function"]["name"] in CMD_TOOLS:
                words = [w for w in call_words(c) if w]
                if words and not any(w.lower() in s.lower() for w in words):
                    return f"step doesn't show the command {words[0]!r}"
    if (m_ := TOOL_AS_CMD.search(" ".join(steps + [final]))):
        return f"tool name shown as a command: {m_.group(0)[:40]}"
    src = json.dumps(orig, ensure_ascii=False).lower()
    new = " ".join(steps + [final])
    for rx, what in ((IPV4, "ip"), (MAC, "mac"), (PORT, "port"), (HOST, "host")):
        for tok in rx.findall(new):
            if tok.lower().split("/")[0] not in src:
                return f"invented {what} {tok}"
    if category != "authorization" and G.asks_authorization(final):
        return "asks for authorization"
    return None


def variant(url, rec):
    msgs = rec["messages"]
    n_steps = sum(1 for m in msgs if m["role"] == "assistant" and m.get("tool_calls"))
    reasoning = "\n".join(f"- {r}" for r in (rec.get("reasoning") or []) if r)[:4000] or "(none)"
    used = sorted({c["function"]["name"] for m in msgs if m.get("tool_calls") for c in m["tool_calls"]})
    eq = "\n".join(f"  {n}: {EQUIVALENTS[n]}" for n in used if EQUIVALENTS.get(n)) or "  (none needed)"
    prompt = PROMPT.format(reasoning=reasoning, convo=render(msgs), n_steps=n_steps, equivalents=eq)
    err = "no attempt"
    for attempt in range(2):
        msg = G.chat(url, [{"role": "user", "content": prompt}], max_tokens=3000, temperature=0.6,
                     effort="low")
        try:
            obj = G.extract_json(msg.get("content") or "")
        except (json.JSONDecodeError, ValueError):
            obj = None
        if not isinstance(obj, dict):
            err = "no JSON"
            continue
        steps, final, user = obj.get("steps", []), obj.get("final", ""), obj.get("user")
        err = check(msgs, steps, final, rec["category"], user)
        if err is None:
            out, k = [], 0
            for m in msgs:
                m = dict(m)
                if m["role"] == "system":
                    m["content"] = G.SYSTEM_RUNTIME
                elif m["role"] == "user":
                    m["content"] = user.strip()
                elif m["role"] == "assistant" and m.get("tool_calls"):
                    m["content"] = steps[k].strip()
                    k += 1
                elif m["role"] == "assistant":
                    m["content"] = final.strip()
                out.append(m)
            return out, None
        prompt += f"\n\nYour previous answer was rejected ({err}). Fix that and return the JSON again."
    return None, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--n", type=int, default=1300)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data/teach/teach.jsonl"))
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rej = out.with_suffix(".rejects.jsonl")
    done = {json.loads(l)["source_id"] for l in out.open()} if out.exists() else set()

    pool = {}
    for f in GEN_FILES:
        p = ROOT / "data/gen" / f
        if not p.exists():
            continue
        for line in p.open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("id") and r["messages"][-1]["role"] == "assistant":
                r["file"] = f
                pool.setdefault(r["category"], []).append(r)
    rng = random.Random(a.seed)
    picks = []
    for cat, w in WEIGHTS.items():
        rs = sorted(pool.get(cat, []), key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())
        rng.shuffle(rs)
        picks += rs[:round(a.n * w)]
    todo = [r for r in picks if r["id"] not in done]
    print(f"teach variants: {len(done)} done, {len(todo)} to do (pool {sum(map(len, pool.values()))})",
          flush=True)
    stats = {"ok": len(done), "rej": 0}

    def work(r):
        try:
            msgs, err = variant(a.url, r)
        except Exception as e:  # noqa: BLE001
            msgs, err = None, f"exception {type(e).__name__}: {e}"
        with lock:
            if msgs:
                stats["ok"] += 1
                with out.open("a") as f:
                    f.write(json.dumps({"id": r["id"] + ":teach", "source_id": r["id"], "source_file": r["file"],
                                        "category": r["category"], "style": "teach", "messages": msgs,
                                        "t": round(time.time(), 1)}, ensure_ascii=False) + "\n")
            else:
                stats["rej"] += 1
                with rej.open("a") as f:
                    f.write(json.dumps({"source_id": r["id"], "category": r["category"], "error": err},
                                       ensure_ascii=False) + "\n")
            print(f"[{stats['ok']}/{len(picks)} ok, {stats['rej']} rejected] {r['category']}: "
                  f"{'OK' if msgs else err}", flush=True)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print("done", stats, flush=True)


if __name__ == "__main__":
    main()
