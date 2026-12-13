#!/usr/bin/env python3
"""Delphyn v0.2 training data for the areas beyond grounded RAG answers (PLAN.md §5 step 4).

Kinds (each example passes an automatic check before it counts; failures are kept with ok=false):
  logs     synthetic Linux logs with known answers (bakeoff scenarios, new seeds); 1/3 ask for JSON, 2/3 for a plain
           analysis. Check: every known fact (IP, user, unit, PID, process, path count) is in the answer.
  phish    the teacher first writes a message (email or SMS: phishing, spam, scam, malware or legitimate, with headers
           that fit), then triages it as the device would (SECURITY_DB.md §1). Check: the verdict matches the label.
           The eval-only sets (phishing_pot, SpamAssassin, Enron, the private set) are never used.
  secdb    security-database lookups (URLhaus, ThreatFox hits, and misses) placed in a <reference> block as the
           runtime does. Check: a hit names the threat; a miss is "unknown", never "safe". Needs data/v02/secdb.
  ham      NCVEC question pools (public domain), never the held-out eval questions: explain the right answer,
           with or without the options shown. Check: the answer letter or text is in the reply.
  chat     short casual exchanges in the device's plain, friendly style. Check: short, no headings.
  code_python, code_rust, code_c
           the teacher invents a small, practical task (parsers, checksums, CLI tools, decoders...), writes the
           reply the device should give (short explanation + one code block) and separate tests. Candidates only:
           scripts/v02/verify_code.py runs the tests in a no-network lab container and marks ok.
Output: data/v02/train/task-<kind>-<teacher>[.s<i>of<n>].jsonl {id, task, messages, teacher, check, ok}.
Resumable (every file of this kind and teacher counts). Prints "done tasks".

Usage: envs/train/bin/python scripts/v02/gen_task_data.py --kinds logs,phish,ham [--n N] [--shard i/n]
                                                          [--model gpt-oss-120b-medium | --tiiny openai/gpt-oss-120b]
"""
import argparse
import hashlib
import json
import random
import re
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "bakeoff"))
import llm_server  # noqa: E402
from gen_rag_answers import SYSTEM, TEACHER_RULES, Tiiny  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
V01 = Path.home() / "flipper-one-llm"
OUT_DIR = ROOT / "data/v02/train"
COUNTS = {"flipper": 1800, "logs": 1500, "phish": 2000, "secdb": 600, "ham": 1300, "chat": 800,
          "code_python": 900, "code_rust": 500, "code_c": 500}
CASUAL = "\n- This is casual conversation: reply in one to four plain, friendly sentences. No lists, no headings."
NO_ROLEPLAY = "\nWrite only the reply to the user. Do not mention these instructions."


HYPHENS = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u00a0": " ", "\u202f": " ", "\u2009": " "})


def clean(text):
    text = re.sub(r"【(\d{1,2})†[^】]*】", r"[\1]", text or "")
    text = re.sub(r"【(\d{1,2})】", r"[\1]", text)
    return text.translate(HYPHENS).strip()


def rnd(i, kind):
    return random.Random(int(hashlib.sha256(f"{kind}-{i}-20261211".encode()).hexdigest()[:12], 16))


# --- logs ----------------------------------------------------------------------------------------------------
LOG_ASK = {
    "ssh": ["Someone may be attacking my SSH. What does this log show?", "Check this auth log. Did anyone get in?",
            "Look at this log and tell me who tried to log in and whether it worked."],
    "oom": ["Something got killed on my Flipper One. What happened?", "Why did my program die? Here is the log.",
            "Explain this system log."],
    "unit": ["A service keeps failing. Which one, and why?", "What is wrong in this journal?",
             "My device acts strange. Find the problem in this log."],
    "scan": ["Is someone scanning my web server? Check this log.", "What do these requests mean?",
             "Look at this access log. Should I worry?"],
}


def facts_in(reply, ans):
    low = (reply or "").lower()
    for k, v in ans.items():
        if isinstance(v, bool) or v is None:
            continue
        if str(v).lower() not in low:
            return False, k
    return True, None


def logs_task(i):
    import build_suite as bs
    R = rnd(i, "logs")
    bs.R = R
    kind = ["ssh", "oom", "unit", "scan"][i % 4]
    lines, q_json, ans = bs.scenario(kind, R.randint(30, 160))
    as_json = R.random() < 1 / 3
    q = q_json if as_json else R.choice(LOG_ASK[kind])
    user = f"```\n" + "\n".join(lines) + f"\n```\n\n{q}" if R.random() < 0.5 else f"{q}\n\n```\n" + "\n".join(lines) + "\n```"
    rules = ("\nReply with the JSON only." if as_json else
             "\nSay what happened in the first sentence. Quote the log lines that show it (exact names, addresses, numbers). "
             "Then give what to do next as numbered steps, with exact commands.")
    return {"system": SYSTEM, "user": user, "teacher_rules": TEACHER_RULES + rules, "check": {"answer": ans, "json": as_json},
            "max_tokens": 3000}


def logs_check(ex, reply):
    if ex["check"]["json"]:
        j = llm_server.first_json(reply) or {}
        ok = all(str(j.get(k)).lower() == str(v).lower() for k, v in ex["check"]["answer"].items())
        return ok, None if ok else "json facts"
    return facts_in(reply, ex["check"]["answer"])


# --- phishing, spam, scams -----------------------------------------------------------------------------------
LABELS = [("phishing", 30), ("spam", 20), ("scam", 15), ("malware", 10), ("legitimate", 25)]
THEMES = ["bank account alert", "parcel delivery", "invoice or payment", "password reset", "cloud storage share",
          "tax refund", "job offer", "prize or lottery", "crypto investment", "tech support", "subscription renewal",
          "social media login", "school or university notice", "utility bill", "online shop order", "charity appeal",
          "meeting invitation", "software update", "newsletter", "two-factor code", "rental or marketplace deal",
          "romance or friendship", "government fine", "voicemail or fax notification", "HR document to sign"]
WRITE_MSG = """Write one realistic {channel} for training a phishing and spam detector. Category: {label}. Theme: {theme}.
Language: {lang}. Sender style: {sender}.
- phishing: impersonates a trusted sender to steal logins, codes or money (lookalike or unrelated sender domain, a link \
to a credential page). spam: unwanted bulk marketing, not impersonation. scam: fraud without a malicious link \
(advance fee, fake invoice to pay, gift cards, crypto). malware: pushes an attachment or download that runs code. \
legitimate: a normal message that can look a little like the others (real notices, newsletters, receipts).
- Use invented companies and invented domains only (never a real company's actual domain). Link targets are shown \
as plain URLs.
- {headers}
- Make it hard: avoid cartoon signs; mix subtle and obvious signs as real messages do.
Reply with JSON only: {{"message": "the full message text as the user would paste it", "signs": ["..."]}}"""
EMAIL_HEADERS = ("Email: start with the headers From, Reply-To (if any), Return-Path, To: you@example.com, Date, Subject "
                 "and an Authentication-Results line (spf, dkim, dmarc) that fits the category, then the body. Mark "
                 "attachments as [attachment: name (type)].")
SMS_HEADERS = "SMS: the sender (a short code, a number or a name) on the first line, then the text."
ASK_PHISH = ["Is this phishing?", "Is this legit?", "I got this. Should I trust it?", "Is this a scam?",
             "Can you check this message?", "What do you think of this?", "Should I click the link?"]
TRIAGE_RULES = """
How to answer (follow exactly):
- First line: "Verdict: <phishing | spam | scam/fraud | malware | suspicious (unclear) | likely legitimate>", then how \
sure you are (high, medium or low).
- Then the evidence as a short list; quote each sign exactly from the message (sender, link, header result, wording).
- Then what to do, as short steps (do not click, verify through another channel, report, delete).
- Never call a message "safe"; the best verdict is "likely legitimate, no warning signs found"."""


def phish_task(i, srv):
    R = rnd(i, "phish")
    label = R.choices([l for l, _ in LABELS], [w for _, w in LABELS])[0]
    channel = "email" if R.random() < 0.75 else "SMS"
    lang = R.choices(["English", "Spanish", "German", "French"], [76, 8, 8, 8])[0]
    sender = R.choice(["a company", "a person", "an automated system", "a government office", "a school", "a small shop"])
    msg = WRITE_MSG.format(channel=channel, label=label, theme=R.choice(THEMES), lang=lang, sender=sender,
                           headers=EMAIL_HEADERS if channel == "email" else SMS_HEADERS)
    reply, _ = srv.chat([{"role": "user", "content": msg}], max_tokens=3000, temperature=0.9)
    j = llm_server.first_json(reply) or {}
    text = clean(str(j.get("message") or ""))
    if len(text) < 40:
        return None
    ask = R.choice(ASK_PHISH)
    user = f"{ask}\n\n```\n{text}\n```" if R.random() < 0.6 else f"{text}\n\n{ask}"
    return {"system": SYSTEM, "user": user, "teacher_rules": TEACHER_RULES + TRIAGE_RULES,
            "check": {"label": label, "channel": channel, "lang": lang, "signs": j.get("signs")}, "max_tokens": 3000}


VERDICT_RX = re.compile(r"verdict:\s*\**\s*(phishing|spam|scam|fraud|malware|suspicious|likely legitimate|legitimate)", re.I)


def phish_check(ex, reply):
    m = VERDICT_RX.search(reply or "")
    if not m:
        return False, "no verdict"
    v = m.group(1).lower()
    v = {"fraud": "scam", "likely legitimate": "legitimate"}.get(v, v)
    if re.search(r"\b(is|looks|it's)\s+safe\b", reply, re.I):
        return False, "called safe"
    lab = ex["check"]["label"]
    bad = {"phishing", "scam", "malware"}  # the same outcome for the user (do not trust it, do not click): swaps are fine
    ok = v == lab or (v in bad and lab in bad)
    return ok, None if ok else f"verdict {v}"


# --- security database lookups -------------------------------------------------------------------------------
SECDB = ROOT / "data/v02/secdb/security.db"
ASK_URL = ["Is this link safe? {x}", "Can I open {x}?", "Someone sent me {x}. Is it dangerous?", "Check {x} for me.",
           "Is {x} malicious?"]


def secdb_task(i, db):
    R = rnd(i, "secdb")
    meta = dict((s, d) for s, d, _, _ in db.execute("SELECT * FROM meta"))
    k = R.random()
    if k < 0.4:
        n = db.execute("SELECT COUNT(*) FROM malicious_url").fetchone()[0]
        url, host, threat, status, first, tags = db.execute("SELECT * FROM malicious_url LIMIT 1 OFFSET ?", (R.randrange(n),)).fetchone()
        x, hit = url, True
        ref = (f"[1] Security DB · URL · URLhaus ({(meta.get('URLhaus') or '')[:10]})\nmatch: threat {threat}; status {status}; "
               f"first seen {(first or '')[:10]}; tags: {tags or 'none'}")
        need = [threat or "malware"]
    elif k < 0.75:
        n = db.execute("SELECT COUNT(*) FROM ioc").fetchone()[0]
        value, typ, ttype, malware, conf, first, tags = db.execute("SELECT * FROM ioc LIMIT 1 OFFSET ?", (R.randrange(n),)).fetchone()
        x, hit = value, True
        ref = (f"[1] Security DB · {typ} · ThreatFox ({(meta.get('ThreatFox') or '')[:10]})\nmatch: malware {malware}; "
               f"threat type {ttype}; confidence {conf}%; first seen {(first or '')[:10]}; tags: {tags or 'none'}")
        need = [str(malware).split(" ")[0]] if malware else []
    else:
        words = ["secure", "login", "account", "verify", "update", "portal", "my", "cloud", "pay", "support", "mail"]
        tld = R.choice(["com", "net", "info", "top", "xyz", "online", "site"])
        x = f"https://{R.choice(words)}-{R.choice(words)}{R.randint(1, 99)}.{tld}/{R.choice(['login', 'verify', 'auth', 'session'])}"
        hit = False
        ref = (f"[1] Security DB · URL and host · URLhaus, ThreatFox ({(meta.get('URLhaus') or '')[:10]})\n"
               "no match (unknown is not the same as safe)")
        need = []
    user = f"<reference>\n{ref}\n</reference>\n\n{R.choice(ASK_URL).format(x=x)}"
    rules = ("\n- A database match: say it is known malicious, give the threat and dates from the reference [1], and "
             "say not to open it." if hit else
             "\n- No match: say it is not in the database, that unknown does not mean safe, and how to check it "
             "further (signs in the address, open it only if you trust the sender, report it).")
    return {"system": SYSTEM, "user": user, "teacher_rules": TEACHER_RULES + rules,
            "check": {"hit": hit, "need": need}, "max_tokens": 2500}


def secdb_check(ex, reply):
    low = (reply or "").lower()
    if re.search(r"\b(is|looks|it's)\s+safe\b", low) and "not" not in low.split("safe")[0][-20:]:
        return False, "called safe"
    if ex["check"]["hit"]:
        flat = re.sub(r"[\s_-]+", "", low)
        ok = all(re.sub(r"[\s_-]+", "", n.lower()) in flat for n in ex["check"]["need"]) and ("[1]" in reply)
        return ok, None if ok else "hit details"
    ok = "unknown" in low or "not in the" in low or "no match" in low
    return ok, None if ok else "miss wording"


# --- Flipper Zero / Flipper One basics (v0.1 feedback: "how do I reboot my Flipper" got an Amazon Echo answer) ---
# Every answer is written from a reference: FLIPPER_CARD (only facts stated in the licensed packs: the Flipper Zero
# firmware docs, GPL-3.0, and the Flipper One MCU firmware docs, MIT) plus the closest pack passages. 40% of the
# examples keep the reference out of the training prompt, so the facts are also learned without retrieval.
PACKS = ROOT / "data/v02/packs"
FLIPPER_CARD = """Flipper devices (summary of the Flipper Zero firmware docs and the Flipper One MCU firmware docs)
- Flipper Zero: a pocket-sized multi-tool from Flipper Devices for Sub-GHz radio, NFC, 125 kHz RFID, infrared, iButton (Dallas 1-Wire contact keys, saved as .ibtn files) and GPIO. It has an STM32WB55 microcontroller with Bluetooth and a microSD card slot. Its firmware is open source (GPL-3.0). On a computer, the qFlipper app connects to it over USB.
- Flipper One: a handheld Linux computer from Flipper Devices that runs Debian 13. It has two processors: the Linux CPU, and a low-power Raspberry Pi RP2350 microcontroller (MCU) that runs the display, buttons, touchpad, LEDs, battery and power.
- They are two different devices. Neither one is a phone, a smart speaker or an Amazon or Google product.
- Flipper Zero hardware reset (restart): press LEFT and BACK and hold for a couple of seconds, then release them. To enter firmware update (DFU) mode: hold LEFT and BACK, release BACK, then release LEFT when the blue LED and the DFU screen show.
- Flipper One restart: it is a Linux computer, so restart it from Linux with `sudo reboot` (or `sudo systemctl reboot`) and shut it down with `sudo poweroff`. The MCU firmware can also restart on its own; LED brightness, backlight level and backlight timeout survive an MCU restart. Button combinations for the Flipper One are in the official guide at docs.flipper.net/one."""
CARD_TERMS = {"flipperzero-fw": ["STM32WB55", "iButton", "Dallas", ".ibtn", "qFlipper", "LEFT", "BACK"], "flipperone-mcu": ["RP2350", "touchpad"]}
# (device, question, search words, words the answer must contain)
FLIPPER_SEEDS = [
    ("zero", "What is a Flipper Zero?", "Flipper Zero", ["flipper zero"]),
    ("zero", "What can a Flipper Zero do?", "sub ghz NFC infrared", ["nfc"]),
    ("one", "What is a Flipper One?", "Flipper One MCU Linux", ["linux"]),
    ("one", "What are you running on?", "Flipper One MCU Linux", ["flipper one"]),
    ("both", "What's the difference between a Flipper Zero and a Flipper One?", "Flipper One MCU", ["zero", "one"]),
    ("both", "Is the Flipper One just a newer Flipper Zero?", "Flipper One MCU", ["linux"]),
    ("one", "What does the MCU in the Flipper One do?", "MCU display buttons LEDs", ["rp2350"]),
    ("zero", "Which chip is in a Flipper Zero?", "STM32WB55", ["stm32wb55"]),
    ("zero", "How do I reboot my Flipper Zero?", "hardware reset LEFT BACK", ["left", "back"]),
    ("zero", "My Flipper Zero is frozen and the buttons do nothing. What do I do?", "hardware reset LEFT BACK", ["left", "back"]),
    ("zero", "My Flipper Zero won't turn on.", "hardware power reset BACK", ["back"]),
    ("zero", "How do I put my Flipper Zero into DFU mode?", "DFU boot LEFT", ["dfu"]),
    ("zero", "A firmware update failed and my Flipper Zero is stuck. How do I recover it?", "DFU recovery update", ["dfu"]),
    ("zero", "How do I update the firmware on my Flipper Zero?", "firmware update qFlipper", ["update"]),
    ("zero", "My computer doesn't see my Flipper Zero over USB.", "qFlipper USB", ["usb"]),
    ("zero", "My Flipper Zero says there's a problem with the SD card.", "microSD card storage", ["sd"]),
    ("zero", "How do I read logs from my Flipper Zero?", "logs CLI", ["log"]),
    ("zero", "How do I open the Flipper Zero command line?", "CLI serial", ["cli"]),
    ("zero", "Can I write my own app for the Flipper Zero?", "ufbt application", ["ufbt"]),
    ("zero", "What file does the Flipper Zero save a Sub-GHz capture in?", "sub file format", [".sub"]),
    ("zero", "What is iButton on the Flipper Zero?", "iButton", ["ibutton"]),
    ("one", "How do I reboot my Flipper One?", "systemctl reboot poweroff", ["reboot"]),
    ("one", "How do I reboot my Flipper?", "systemctl reboot poweroff", ["reboot"]),
    ("one", "My Flipper is acting weird. Should I restart it?", "systemctl reboot poweroff", ["reboot"]),
    ("one", "How do I shut down my Flipper One?", "systemctl poweroff shutdown", ["poweroff"]),
    ("one", "The screen on my Flipper One froze but I can still SSH in. What now?", "MCU restart display", ["reboot"]),
    ("one", "My Flipper One's LEDs went back to default colours after a while. Why?", "MCU restart settings LED", ["mcu"]),
    ("one", "How do I update the MCU firmware on my Flipper One?", "firmware update from Linux slot", ["firmware"]),
    ("one", "How do I see why my Flipper One crashed last time?", "journalctl logs boot", ["journalctl"]),
    ("one", "My Flipper One is running slow. How do I check what's using the CPU?", "top processes", ["top"]),
    ("one", "My Flipper One says the disk is full. How do I find what's taking space?", "du df disk", ["df"]),
    ("one", "How do I install a program on my Flipper One?", "apt install package", ["apt"]),
    ("one", "How do I check the battery on my Flipper One?", "battery", ["battery"]),
    ("one", "Can my Flipper One run Flipper Zero apps?", "Flipper One MCU Linux", ["linux"]),
    ("one", "Is my Flipper an Alexa?", "Flipper One MCU Linux", ["flipper"]),
    ("one", "Turn it off and back on again?", "systemctl reboot poweroff", ["reboot"]),
]
ASK_STYLE = ["a short, casual message with no capital letters", "a worried beginner, two sentences", "a terse expert, one line",
             "a polite question", "a message with a small typo", "the question as written"]


def flipper_ref(db, seed, R):
    """The card as [1], then up to 3 pack passages that match the seed's search words."""
    dev, _, words, _ = seed
    srcs = {"zero": ("flipperzero-fw",), "one": ("flipperone-mcu", "tldr", "man", "debian"), "both": ("flipperone-mcu", "flipperzero-fw")}[dev]
    q = " OR ".join(w for w in re.findall(r"[A-Za-z0-9]+", words) if len(w) > 1)
    rows = db.execute("SELECT p.title, p.text, p.source FROM passages p JOIN passages_fts f ON f.rowid = p.rowid "
                      "WHERE passages_fts MATCH ? ORDER BY bm25(passages_fts) LIMIT 40", (q,)).fetchall()
    rank = lambda r: next((k for k, s in enumerate(srcs) if r[2].startswith(s)), 99)  # noqa: E731 (Flipper docs, tldr first)
    rows = sorted((r for r in rows if rank(r) < 99), key=rank)[:3]
    parts = [f"[1] {FLIPPER_CARD}"] + [f"[{k}] {t}\n{x[:1200]}" for k, (t, x, _) in enumerate(rows, 2)]
    return "\n\n".join(parts)


def flipper_task(i, srv, db):
    R = rnd(i, "flipper")
    seed = FLIPPER_SEEDS[i % len(FLIPPER_SEEDS)]
    style = R.choice(ASK_STYLE)
    q = seed[1]
    if style != "the question as written":
        r, _ = srv.chat([{"role": "user", "content": f"Rewrite this question as {style}, keeping its meaning and the "
                          f"device name as written (or 'my Flipper' if it says that). Reply with the question only.\n\n{q}"}],
                        max_tokens=1500, temperature=0.9)
        r = clean(r).strip().strip('"')
        if r and len(r) < 300:
            q = r
    ref = flipper_ref(db, seed, R)
    hidden = R.random() < 0.4
    vague = re.search(r"\bmy flipper\b(?!\s*(zero|one))", q, re.I)
    rules = (("\n- The user wrote \"my Flipper\" without saying which: you run on a Flipper One, so answer for the "
              "Flipper One, then add one sentence for the Flipper Zero in case they mean that one.") if vague else
             "\n- Answer only about the device the user asks about.")
    rules += ("\n- Describe each feature only as the reference does; add no frequencies, protocols or numbers it lacks."
             "\n- Use only the facts in the reference. Never guess button combinations, hardware or specifications "
             "that the reference does not give; point to docs.flipper.net instead.")
    if hidden:  # the facts are taught, not cited: the training prompt has no reference
        user = q
        rules += ("\n- Facts to use (the user cannot see them; do not cite [n] and do not mention a reference):\n" + ref)
    else:
        user = f"<reference>\n{ref}\n</reference>\n\n{q}"
    return {"system": SYSTEM, "user": user, "teacher_rules": TEACHER_RULES + rules,
            "check": {"seed": seed[1], "need": seed[3], "hidden": hidden, **({"ref": ref} if hidden else {})},
            "max_tokens": 3000}


NOT_FLIPPER = re.compile(r"\b(alexa|amazon|echo dot|smart speaker|google home|homepod|siri)\b", re.I)


def flipper_check(ex, reply):
    low = (reply or "").lower()
    m = NOT_FLIPPER.search(reply or "")
    if m and not re.search(r"(not|neither|isn't|is not)[^.]{0,40}" + re.escape(m.group(0).lower()), low):
        return False, "wrong device"
    if "flipper" not in low:
        return False, "no device name"
    if not all(n in low for n in ex["check"]["need"]):
        return False, "missing fact"
    if ex["check"]["hidden"]:
        ok = "reference" not in low
        return ok, None if ok else "cites hidden reference"
    ok = bool(re.search(r"\[\d\]", reply))
    return ok, None if ok else "no citation"


def check_flipper_card():
    """FLIPPER_CARD may state only what the packs say: its key terms must be in the licensed sources."""
    db = sqlite3.connect(f"file:{PACKS / 'core.db'}?mode=ro", uri=True, check_same_thread=False)
    for src, terms in CARD_TERMS.items():
        for t in terms:
            n = db.execute("SELECT COUNT(*) FROM passages WHERE source = ? AND text LIKE ?", (src, f"%{t}%")).fetchone()[0]
            assert n, f"card term {t!r} not in {src}"
    return db


# --- ham radio -----------------------------------------------------------------------------------------------
def ham_pool():
    pools = {q["id"]: q for q in json.loads((ROOT / "data/v02/ref/ham/pools.json").read_text())}
    hold = set(json.loads((ROOT / "data/v02/ref/ham/ham_holdout.json").read_text()))
    return [pools[k] for k in sorted(pools) if k not in hold and not pools[k].get("figure")]


def ham_task(i, pool):
    R = rnd(i, "ham")
    q = pool[i % len(pool)]
    opts = "\n".join(f"{k}. {v}" for k, v in q["options"].items())
    if R.random() < 0.5:
        user = f"{R.choice(['Help me with this ham radio exam question:', 'Which answer is right, and why?', 'Explain this one:'])}\n\n{q['question']}\n{opts}"
        need = q["answer"]
    else:
        user = q["question"].replace("Which of the following", "What").rstrip()
        need = q["answer_text"]
    rules = (f"\n- The correct answer is {q['answer']}. {q['answer_text']} (pool {q['id']}, rule {q.get('ref') or 'n/a'}). "
             "Give it first, then explain why in 2-5 plain sentences, as a patient instructor. Do not mention that you "
             "were told the answer.")
    return {"system": SYSTEM, "user": user, "teacher_rules": rules, "check": {"need": need, "id": q["id"]}, "max_tokens": 2000}


def ham_check(ex, reply):
    need = ex["check"]["need"]
    if len(need) == 1:
        ok = re.search(rf"\b{need}\b", reply or "") is not None
    else:
        words = [w for w in re.findall(r"[a-z0-9]{4,}", need.lower())][:4]
        ok = all(w in (reply or "").lower() for w in words)
    return ok, None if ok else "answer missing"


# --- casual chat ---------------------------------------------------------------------------------------------
CHAT_TOPICS = ["a greeting", "thanks after help", "what the assistant can do", "a joke request", "feeling bored",
               "a good morning", "asking the assistant's name", "a compliment", "being tired after work",
               "a question about the weather (no internet here)", "what to name a new project", "a fun fact request",
               "goodbye", "asking if it is offline", "a short complaint that something did not work",
               "small talk about hacking hardware as a hobby", "asking for a motivating word", "a random 'hi?'"]


def chat_task(i, srv):
    R = rnd(i, "chat")
    msg = (f"Write one short casual message a user might send to the assistant on their Flipper One. Topic: "
           f"{R.choice(CHAT_TOPICS)}. Tone: {R.choice(['friendly', 'terse', 'playful', 'tired', 'curious'])}. "
           "Reply with the user's message only.")
    reply, _ = srv.chat([{"role": "user", "content": msg}], max_tokens=1500, temperature=1.0)
    user = clean(reply).strip('"')
    if not user or len(user) > 400:
        return None
    return {"system": SYSTEM, "user": user, "teacher_rules": CASUAL, "check": {}, "max_tokens": 1500}


def chat_check(ex, reply):
    ok = len((reply or "").split()) <= 90 and not re.search(r"^#|^\s*[-*] ", reply or "", re.M)
    return ok, None if ok else "too long or formatted"


# --- code ----------------------------------------------------------------------------------------------------
CODE_THEMES = ["parse NMEA GPS sentences", "compute a CRC-16/CCITT or CRC-32", "hex dump a buffer", "parse a MAC or IP address",
               "decode a simple TLV packet", "rate-limit events", "parse /proc/meminfo-style text", "base64 or hex encode",
               "ring buffer", "parse key=value config files", "summarize a log by severity", "validate a checksum",
               "convert frequencies and wavelengths", "parse an ISO 8601 timestamp", "match glob patterns",
               "decode a little-endian sensor frame", "compute moving averages", "split a command line into arguments",
               "parse CSV with quotes", "find duplicate files by content hash", "bit field packing", "URL parsing",
               "parse a Wi-Fi scan listing", "Morse code encode and decode", "IPv4 subnet math", "run-length encoding",
               "semantic version comparison", "simple state machine for a protocol", "parse an HTTP request line"]
LANG = {"code_python": ("Python 3 (standard library only)", "python",
                        "plain assert statements at top level that call the solution"),
        "code_rust": ("Rust (std only, edition 2021)", "rust",
                      "a `fn main()` with assert!/assert_eq! calls; the solution itself has no main"),
        "code_c": ("C99 (standard library only)", "c",
                   "a `int main(void)` using assert() from <assert.h>; the solution itself has no main")}
WRITE_CODE = """Invent one small, practical programming task for a {lang} programmer using a handheld Linux computer: \
{theme}. Not a known benchmark or exercise problem (not HumanEval, LeetCode, Exercism or Rosetta Code).
Write three sections, exactly with these headings:
### REQUEST
What the user asks, in 1-4 sentences, as a real user would write it (name the function and its signature).
### ANSWER
The reply the assistant should give: one or two sentences, then the complete solution in one ```{fence} block, then \
at most three short sentences on how to use it or the edge cases it handles.
### TESTS
One ```{fence} block with {tests}. At least 6 checks, including edge cases. They must pass against the solution."""


def code_task(i, srv, kind):
    R = rnd(i, kind)
    lang, fence, tests = LANG[kind]
    reply, _ = srv.chat([{"role": "user", "content": WRITE_CODE.format(lang=lang, theme=R.choice(CODE_THEMES), fence=fence, tests=tests)}],
                        max_tokens=6000, temperature=0.8)
    parts = re.split(r"^###\s*(REQUEST|ANSWER|TESTS)\s*$", clean(reply), flags=re.M)
    sec = {parts[k]: parts[k + 1].strip() for k in range(1, len(parts) - 1, 2)}
    if not all(sec.get(k) for k in ("REQUEST", "ANSWER", "TESTS")):
        return None
    return {"done": True, "system": SYSTEM, "user": sec["REQUEST"], "answer": sec["ANSWER"],
            "check": {"tests": sec["TESTS"], "lang": fence, "verified": None}}


# --- driver --------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", required=True)
    ap.add_argument("--n", type=int, default=0, help="examples per kind (default: COUNTS)")
    ap.add_argument("--shard", default="")
    ap.add_argument("--start", type=int, default=0, help="first example number (extra batches: no overlap with others)")
    ap.add_argument("--model", default="gpt-oss-120b-medium")
    ap.add_argument("--tiiny", default="")
    ap.add_argument("--port", type=int, default=8196)
    ap.add_argument("--recheck", action="store_true", help="re-clean stored answers and re-run the checks (no teacher)")
    a = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.recheck:
        fn = {"flipper": flipper_check, "logs": logs_check, "phish": phish_check, "secdb": secdb_check, "ham": ham_check, "chat": chat_check}
        for kind in a.kinds.split(","):
            for g in sorted(OUT_DIR.glob(f"task-{kind}-*.jsonl")):
                rows, n = [json.loads(l) for l in open(g)], 0
                for r in rows:
                    if "messages" not in r:
                        continue
                    r["messages"][2]["content"] = clean(r["messages"][2]["content"])
                    ok, why = fn[kind]({"check": r["check"]}, r["messages"][2]["content"])
                    r["ok"], r["check"]["why"] = ok, why
                    n += ok
                tmp = g.with_suffix(".tmp")
                tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
                tmp.replace(g)
                print(f"[recheck] {g.name}: {n} of {len(rows)} pass", flush=True)
        return
    sfx = f".s{a.shard.replace('/', 'of')}" if a.shard else ""
    si, sn = map(int, a.shard.split("/")) if a.shard else (0, 1)
    teacher = a.model + ("-tiiny" if a.tiiny else "")
    pool = db = None
    srv = Tiiny(a.tiiny) if a.tiiny else llm_server.Server(a.model, port=a.port, log=OUT_DIR / f"task-{a.model}.server.log")
    with srv:
        for kind in a.kinds.split(","):
            n = a.n or COUNTS[kind]
            out = OUT_DIR / f"task-{kind}-{teacher}{sfx}{f'.from{a.start}' if a.start else ''}.jsonl"
            done = set()
            for g in OUT_DIR.glob(f"task-{kind}-{a.model}*.jsonl"):
                done |= {r["id"] for r in map(json.loads, open(g)) if "error" not in r}
            todo = [i for i in range(a.start, n) if i % sn == si and f"{kind}-{i:05d}" not in done]
            print(f"[tasks] {kind}: {len(done)} done; {len(todo)} to write with {teacher}", flush=True)
            if kind == "ham":
                pool = ham_pool()
            if kind == "flipper":
                fdb = check_flipper_card()
            if kind == "secdb":
                db = sqlite3.connect(f"file:{SECDB}?mode=ro", uri=True, check_same_thread=False)
            lock = threading.Lock()
            dblock = threading.Lock()

            def one(i):
                iid = f"{kind}-{i:05d}"
                try:
                    if kind == "flipper":
                        with dblock:
                            ex = flipper_task(i, srv, fdb)
                    elif kind == "logs":
                        ex = logs_task(i)
                    elif kind == "phish":
                        ex = phish_task(i, srv)
                    elif kind == "secdb":
                        with dblock:
                            ex = secdb_task(i, db)
                    elif kind == "ham":
                        ex = ham_task(i, pool)
                    elif kind == "chat":
                        ex = chat_task(i, srv)
                    else:
                        ex = code_task(i, srv, kind)
                    if ex is None:
                        return {"id": iid, "task": kind, "teacher": teacher, "ok": False, "check": {"why": "bad draft"}}
                    if ex.get("done"):  # code: the teacher wrote the answer with the task; verify_code.py tests it
                        answer = ex["answer"]
                        ok, why = None, "not verified yet"
                    else:
                        reply, _ = srv.chat([{"role": "system", "content": ex["system"] + "\n" + ex["teacher_rules"] + NO_ROLEPLAY},
                                             {"role": "user", "content": ex["user"]}], max_tokens=ex["max_tokens"], temperature=0.4)
                        answer = clean(reply)
                        if ex["check"].get("hidden"):
                            answer = re.sub(r"\s?\[\d{1,2}\](\[\d{1,2}\])*", "", answer)
                        if not answer:
                            return {"id": iid, "error": "empty reply"}
                        ok, why = {"flipper": flipper_check, "logs": logs_check, "phish": phish_check, "secdb": secdb_check, "ham": ham_check,
                                   "chat": chat_check}[kind](ex, answer)
                    return {"id": iid, "task": kind, "teacher": teacher,
                            "messages": [{"role": "system", "content": ex["system"]}, {"role": "user", "content": ex["user"]},
                                         {"role": "assistant", "content": answer}],
                            "check": {**ex["check"], "why": why}, "ok": ok}
                except Exception as e:  # noqa: BLE001
                    return {"id": iid, "error": str(e)[:300]}

            good = m = 0
            with open(out, "a") as f, ThreadPoolExecutor(srv.cfg["slots"]) as ex:
                for fu in as_completed([ex.submit(one, i) for i in todo]):
                    r = fu.result()
                    m += 1
                    good += bool(r.get("ok"))
                    with lock:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        f.flush()
                    if m % 25 == 0:
                        print(f"[tasks] {kind}: {m}/{len(todo)} written, {good} passed their check", flush=True)
            print(f"[tasks] {kind}: {m} written, {good} passed", flush=True)
    print("done tasks", flush=True)


if __name__ == "__main__":
    main()
