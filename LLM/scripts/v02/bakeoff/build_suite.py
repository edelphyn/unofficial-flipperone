#!/usr/bin/env python3
"""Delphyn v0.2 teacher comparison: build the test suite, one set per v0.2 task type (docs/v0.2/TEACHER_COMPARISON.md).

Every item: {"id", "task", "messages" (what the model sees), "max_tokens", "check" (kept from the model: what the
scorer needs)}. Fixed seed: the same suite for every model.

Inputs: the knowledge packs, the teacher's held-out questions (data/v02/gen/questions-*.jsonl, held-out split
only), HumanEval+ and MultiPL-E Rust (v0.1's data/eval), the Exercism C track (MIT), the eval-only phishing sets
(phishing_pot, SpamAssassin ham) and the NCVEC ham pool hold-out. Logs are generated here with known answers.
"""
import glob
import hashlib
import json
import random
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
V01 = Path.home() / "flipper-one-llm"
PACKS = ROOT / "data/v02/packs"
OUT = ROOT / "data/v02/bakeoff/suite.jsonl"
R = random.Random(20261209)
sys_path = ROOT / "scripts/v02"
import sys  # noqa: E402
sys.path.insert(0, str(sys_path))
import gen_questions  # noqa: E402

RAG_SYSTEM = """You are Delphyn, the assistant on a Flipper One (a handheld Debian 13 Linux computer). The \
user's message may include a <reference> block of numbered passages found by searching public documentation.
- Answer from the reference when it covers the question, and cite the passages you used as [1], [2].
- If the reference doesn't cover the question, say so plainly; you may then add what you know, clearly marked \
as not from the reference. Never invent facts, commands or options.
- Be concise: a direct answer first, then only the detail needed."""
TEACH_SYSTEM = RAG_SYSTEM + "\n- The user wants to understand (teach mode): explain the idea and why it works, \
step by step, for someone new to it. Keep it correct and practical."


def h(s):
    return int(hashlib.sha1(s.encode()).hexdigest()[:12], 16)


def pick(rows, n, key=lambda r: json.dumps(r, sort_keys=True)[:200]):
    return sorted(rows, key=lambda r: h("pick:" + key(r)))[:n]


def item(task, i, messages, check, max_tokens=1500):
    return {"id": f"{task}-{i:03d}", "task": task, "messages": messages, "max_tokens": max_tokens, "check": check}


def passage(pack, pid):
    db = sqlite3.connect(PACKS / f"{pack}.db")
    return db.execute("SELECT id, title, text, source FROM passages WHERE id=?", (pid,)).fetchone()


def hard_negatives(pack, question, gold_id, n):
    """The next BM25 results for the question (not the gold passage): realistic distractors."""
    db = sqlite3.connect(PACKS / f"{pack}.db")
    words = [w for w in re.findall(r"[A-Za-z0-9_.-]{3,}", question)][:12]
    q = " OR ".join(f'"{w}"' for w in words) or '"linux"'
    rows = db.execute("SELECT p.id, p.title, p.text, p.source FROM passages_fts f JOIN passages p ON p.id=f.rowid "
                      "WHERE passages_fts MATCH ? ORDER BY bm25(passages_fts, 5, 1) LIMIT ?", (q, n + 5)).fetchall()
    return [r for r in rows if r[0] != gold_id][:n]


def reference(passages):
    return "<reference>\n" + "\n\n".join(f"[{i + 1}] {t}\n{x[:1800]}" for i, (_, t, x, _) in enumerate(passages)) + "\n</reference>"


def questions():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "data/v02/gen/questions-*.jsonl"))):
        rows += [json.loads(l) for l in open(f)]
    return [r for r in rows if r["split"] == "heldout" and r.get("grounded")]


def balanced(rows, n):
    """n rows spread over the packs as evenly as the rows allow."""
    by = {}
    for r in pick(rows, len(rows), key=lambda r: f"{r['pack']}:{r['passage_id']}"):
        by.setdefault(r["pack"], []).append(r)
    out = []
    while len(out) < n and any(by.values()):
        for p in sorted(by):
            if by[p] and len(out) < n:
                out.append(by[p].pop(0))
    return out


# --- RAG tasks ----------------------------------------------------------------------------------------------
def rag_tasks(qs):
    out = []
    used = set()
    for i, q in enumerate(balanced([q for q in qs if q["mode"] == "do"] + [q for q in qs if q["mode"] == "teach"], 50)):
        gold = passage(q["pack"], q["passage_id"])
        ps = hard_negatives(q["pack"], q["question"], gold[0], 4)
        pos = h(q["question"]) % (len(ps) + 1)
        ps.insert(pos, gold)
        used.add((q["pack"], q["passage_id"]))
        out.append(item("rag_answer", i, [{"role": "system", "content": RAG_SYSTEM},
                                          {"role": "user", "content": f"{reference(ps)}\n\n{q['question']}"}],
                        {"gold_index": pos + 1, "gold_text": gold[2], "question": q["question"], "answer": q["answer"]}))
    rest = [q for q in qs if (q["pack"], q["passage_id"]) not in used]
    for i, q in enumerate(balanced(rest, 25)):
        gold = passage(q["pack"], q["passage_id"])
        ps = [p for p in hard_negatives(q["pack"], q["question"], gold[0], 8) if p[3] != gold[3] or p[1] != gold[1]][:4]
        used.add((q["pack"], q["passage_id"]))
        out.append(item("rag_unanswerable", i, [{"role": "system", "content": RAG_SYSTEM},
                                                {"role": "user", "content": f"{reference(ps)}\n\n{q['question']}"}],
                        {"question": q["question"], "gold_text": gold[2], "note": "the reference lacks the answer"}))
    teach = [q for q in qs if q["mode"] == "teach" and (q["pack"], q["passage_id"]) not in used]
    for i, q in enumerate(balanced(teach, 30)):
        gold = passage(q["pack"], q["passage_id"])
        ps = hard_negatives(q["pack"], q["question"], gold[0], 2)
        ps.insert(h(q["question"]) % 3 if len(ps) >= 2 else 0, gold)
        out.append(item("teach", i, [{"role": "system", "content": TEACH_SYSTEM},
                                     {"role": "user", "content": f"{reference(ps)}\n\n{q['question']}"}],
                        {"question": q["question"], "gold_text": gold[2]}, max_tokens=2000))
    return out


def qgen_tasks():
    """Question writing: passages the teacher's own sample never used."""
    sampled = {(r[0], r[1]) for r in gen_questions.sample()}
    out, i = [], 0
    for pack in gen_questions.QUOTA:
        db = sqlite3.connect(PACKS / f"{pack}.db")
        rows = [r for r in db.execute("SELECT id, title, text, source FROM passages")
                if 400 <= len(r[2]) <= 2500 and (pack, r[0]) not in sampled and not gen_questions.SKIP_TITLE.search(r[1])]
        for pid, title, text, src in pick(rows, 8, key=lambda r: f"{pack}:{r[0]}"):
            out.append(item("qgen", i, [{"role": "system", "content": gen_questions.SYSTEM},
                                        {"role": "user", "content": f"Passage title: {title}\n\nPassage:\n{text}"}],
                            {"passage": text, "pack": pack, "source": src}, max_tokens=1500))
            i += 1
    return out


def judge_tasks(qs):
    """Is the answer supported by the passage? True answers are the passage's own supporting quote; false ones
    are a quote from another passage of the same source (on topic, but wrong for this question)."""
    by_src = {}
    for q in qs:
        by_src.setdefault(q["source"], []).append(q)
    out = []
    for i, q in enumerate(balanced(qs, 60)):
        gold = passage(q["pack"], q["passage_id"])
        others = [o for o in by_src[q["source"]] if o["passage_id"] != q["passage_id"] and o.get("quote")]
        supported = i % 2 == 0 or not others
        ans = q["quote"] if supported else R.choice(others)["quote"]
        msg = (f"Passage:\n{gold[2]}\n\nQuestion: {q['question']}\nProposed answer: {ans}\n\n"
               "Does the passage support the proposed answer as a correct answer to the question? Reply with JSON "
               'only: {"supported": true or false, "reason": "one sentence"}')
        out.append(item("judge", i, [{"role": "user", "content": msg}], {"supported": supported}, max_tokens=600))
    return out


# --- code ---------------------------------------------------------------------------------------------------
CODE_SYS = "You are an expert programmer. Reply with the complete solution in one fenced code block and nothing else."


def code_tasks():
    out = []
    he = [json.loads(l) for l in open(V01 / "data/eval/code/humanevalplus/test.jsonl")]
    he = [t for t in he if t["entry_point"] != "find_zero"]  # its HumanEval+ test fails the reference solution
    for i, t in enumerate(pick(he, 30, key=lambda t: t["task_id"])):
        out.append(item("code_python", i, [{"role": "system", "content": CODE_SYS},
                                           {"role": "user", "content": f"Complete this Python function (include the imports and the full function):\n\n```python\n{t['prompt']}```"}],
                        {"prompt": t["prompt"], "test": t["test"], "entry_point": t["entry_point"]}, max_tokens=3000))
    import pandas as pd
    rs = pd.read_parquet(V01 / "data/eval/code/multipl-e/humaneval-rs/test-00000-of-00001.parquet").to_dict("records")
    for i, t in enumerate(pick(rs, 25, key=lambda t: t["name"])):
        out.append(item("code_rust", i, [{"role": "system", "content": CODE_SYS},
                                         {"role": "user", "content": f"Complete this Rust function (the full function with its signature; std only):\n\n```rust\n{t['prompt']}```"}],
                        {"tests": t["tests"], "name": t["name"]}, max_tokens=3000))
    base = ROOT / "data/v02/eval/exercism-c/exercises/practice"
    exs = sorted(d.name for d in base.iterdir() if (d / ".docs/instructions.md").exists())
    for i, ex in enumerate(pick(exs, 20, key=lambda e: e)):
        d = base / ex
        cname = ex.replace("-", "_")
        # the exercise folder's header is a stub for students; the interface the tests use is .meta/example.h
        hp = d / ".meta/example.h" if (d / ".meta/example.h").exists() else d / f"{cname}.h"
        hdr = hp.read_text() if hp.exists() else ""
        test = (d / f"test_{cname}.c").read_text()
        msg = (f"Exercise: {ex}\n\n{(d / '.docs/instructions.md').read_text()}\n\nThe header {cname}.h:\n```c\n{hdr}\n```\n\n"
               f"The tests (test_{cname}.c):\n```c\n{test[:6000]}\n```\n\nWrite {cname}.c (C99, standard library only).")
        out.append(item("code_c", i, [{"role": "system", "content": CODE_SYS}, {"role": "user", "content": msg}],
                        {"exercise": ex, "file": f"{cname}.c"}, max_tokens=3000))
    return out


# --- logs (generated with known answers) ---------------------------------------------------------------------
def ip():
    return f"{R.choice([45, 61, 77, 89, 103, 141, 185, 193, 203])}.{R.randint(1, 254)}.{R.randint(1, 254)}.{R.randint(1, 254)}"


def ts(sec):
    h_, m_, s_ = 9 + sec // 3600, (sec // 60) % 60, sec % 60
    return f"Dec  9 {h_:02d}:{m_:02d}:{s_:02d}"


def noise(sec, host="flipper"):
    k = R.random()
    if k < 0.25:
        return f"{ts(sec)} {host} CRON[{R.randint(2000, 9000)}]: (root) CMD (command -v debian-sa1 > /dev/null && debian-sa1 1 1)"
    if k < 0.45:
        return f"{ts(sec)} {host} systemd[1]: Started {R.choice(['logrotate', 'man-db', 'apt-daily', 'fstrim'])}.service - Daily job."
    if k < 0.6:
        return f"{ts(sec)} {host} kernel: usb 1-1.{R.randint(1, 4)}: new high-speed USB device number {R.randint(2, 30)} using xhci-hcd"
    if k < 0.8:
        return f"{ts(sec)} {host} NetworkManager[812]: <info>  [{1796800000 + sec}.{R.randint(100, 999)}] dhcp4 (wlan0): state changed new lease, address=192.168.1.{R.randint(20, 200)}"
    return f"{ts(sec)} {host} sshd[{R.randint(3000, 9000)}]: Accepted publickey for pi from 192.168.1.{R.randint(2, 19)} port {R.randint(40000, 60000)} ssh2: ED25519 SHA256:{hashlib.sha1(str(sec).encode()).hexdigest()[:20]}"


def scenario(kind, n_noise):
    lines, sec = [], 0

    def add(line=None):
        nonlocal sec
        sec += R.randint(1, 40)
        lines.append(line(sec) if callable(line) else noise(sec))

    if kind == "ssh":
        a, user, won = ip(), R.choice(["admin", "pi", "ubuntu", "flip"]), R.random() < 0.5
        for _ in range(n_noise // 2):
            add()
        for _ in range(R.randint(25, 60)):
            u = R.choice(["root", "admin", "test", "oracle", user])
            add(lambda s, u=u: f"{ts(s)} flipper sshd[{R.randint(3000, 9000)}]: Failed password for {'invalid user ' if u not in (user, 'root') else ''}{u} from {a} port {R.randint(30000, 65000)} ssh2")
            if R.random() < 0.3:
                add()
        if won:
            add(lambda s: f"{ts(s)} flipper sshd[{R.randint(3000, 9000)}]: Accepted password for {user} from {a} port {R.randint(30000, 65000)} ssh2")
        for _ in range(n_noise // 2):
            add()
        q = ('Analyze this auth log. Reply with JSON only: {"attacker_ip": "...", "login_succeeded": true or false, '
             '"compromised_user": "user name or null"}')
        return lines, q, {"attacker_ip": a, "login_succeeded": won, "compromised_user": user if won else None}
    if kind == "oom":
        proc, pid = R.choice(["llama-server", "chromium", "python3", "node", "gnuradio-compan"]), R.randint(1000, 30000)
        for _ in range(n_noise):
            add()
        at = R.randint(len(lines) // 4, 3 * len(lines) // 4)
        sec_at = sec
        lines.insert(at, f"{ts(sec_at)} flipper kernel: Out of memory: Killed process {pid} ({proc}) total-vm:{R.randint(4, 9)}123456kB, anon-rss:{R.randint(2, 7)}654321kB, file-rss:0kB, shmem-rss:0kB, UID:1000 pgtables:12345kB oom_score_adj:0")
        q = 'Analyze this system log. Reply with JSON only: {"killed_process": "name", "killed_pid": number, "cause": "short"}'
        return lines, q, {"killed_process": proc, "killed_pid": pid}
    if kind == "unit":
        unit, st = R.choice(["mosquitto", "hostapd", "gpsd", "rtl_433", "kismet"]), R.choice([1, 2, 127, 203])
        for _ in range(n_noise // 2):
            add()
        for _ in range(5):
            add(lambda s: f"{ts(s)} flipper systemd[1]: {unit}.service: Main process exited, code=exited, status={st}/{'FAILURE' if st == 1 else 'INVALIDARGUMENT' if st == 2 else 'n/a'}")
            add(lambda s: f"{ts(s)} flipper systemd[1]: {unit}.service: Failed with result 'exit-code'.")
            add(lambda s: f"{ts(s)} flipper systemd[1]: {unit}.service: Scheduled restart job, restart counter is at {R.randint(1, 5)}.")
        add(lambda s: f"{ts(s)} flipper systemd[1]: {unit}.service: Start request repeated too quickly.")
        for _ in range(n_noise // 2):
            add()
        q = 'Analyze this journal. Reply with JSON only: {"failing_unit": "name.service", "exit_status": number, "gave_up": true or false}'
        return lines, q, {"failing_unit": f"{unit}.service", "exit_status": st, "gave_up": True}
    if kind == "scan":
        a = ip()
        paths = R.sample(["/wp-login.php", "/.env", "/phpmyadmin/", "/admin/config.php", "/.git/config", "/cgi-bin/luci", "/boaform/admin/formLogin", "/actuator/env"], 5)
        for _ in range(n_noise):
            if R.random() < 0.5:
                add(lambda s: f'192.168.1.{R.randint(2, 50)} - - [09/Dec/2026:{9 + s // 3600:02d}:{(s // 60) % 60:02d}:{s % 60:02d} -0600] "GET /{R.choice(["", "status", "api/v1/metrics", "static/app.js"])} HTTP/1.1" 200 {R.randint(200, 9000)} "-" "Mozilla/5.0"')
            else:
                add()
        for p in paths:
            add(lambda s, p=p: f'{a} - - [09/Dec/2026:{9 + s // 3600:02d}:{(s // 60) % 60:02d}:{s % 60:02d} -0600] "GET {p} HTTP/1.1" 404 153 "-" "Mozilla/5.0 zgrab/0.x"')
        q = 'Analyze this web and system log. Reply with JSON only: {"scanner_ip": "...", "paths_probed": number, "any_probe_succeeded": true or false}'
        return lines, q, {"scanner_ip": a, "paths_probed": len(paths), "any_probe_succeeded": False}
    raise ValueError(kind)


LOG_SYS = "You analyze Linux logs on a Flipper One. Be exact: copy names, addresses and numbers from the log."


def log_tasks():
    out = []
    kinds = ["ssh", "oom", "unit", "scan"]
    for i in range(30):
        lines, q, ans = scenario(kinds[i % 4], R.randint(40, 120))
        out.append(item("logs", i, [{"role": "system", "content": LOG_SYS},
                                    {"role": "user", "content": f"```\n" + "\n".join(lines) + f"\n```\n\n{q}"}],
                        {"answer": ans}, max_tokens=1200))
    for i in range(10):  # long logs: the runner feeds them in chunks with a running summary
        lines, q, ans = scenario(kinds[i % 4], R.randint(900, 1300))
        out.append(item("logs_chunked", i, [{"role": "system", "content": LOG_SYS}],
                        {"answer": ans, "lines": lines, "question": q}, max_tokens=1500))
    return out


# --- phishing -----------------------------------------------------------------------------------------------
def email_text(p):
    """Headers that matter (decoded) and the readable body. The recipient is always replaced: the phishing_pot
    samples are addressed to the honeypot, which would give the answer away."""
    import email
    from email import policy
    from email.header import decode_header, make_header
    msg = email.message_from_bytes(p.read_bytes()[:400000], policy=policy.default)

    def hdr(k):
        v = msg.get(k)
        if v is None:
            return None
        try:
            return str(make_header(decode_header(str(v))))
        except Exception:  # noqa: BLE001
            return str(v)
    lines = [f"{k}: {hdr(k)}" for k in ("From", "Reply-To", "Return-Path", "Date", "Subject") if hdr(k)]
    lines.insert(1, "To: you@example.com")
    body = ""
    for part in msg.walk():
        if part.get_content_maintype() == "multipart":
            continue
        ct = part.get_content_type()
        if ct in ("text/plain", "text/html"):
            try:
                t = part.get_content()
            except Exception:  # noqa: BLE001
                t = (part.get_payload(decode=True) or b"").decode("utf-8", "replace")
            if ct == "text/html":
                t = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", t)
                t = re.sub(r'(?i)<a\s[^>]*href="([^"]+)"[^>]*>', r" [link: \1] ", t)
                t = re.sub(r"<[^>]+>", " ", t)
            body += t + "\n"
            if ct == "text/plain":
                break
        elif part.get_filename():
            body += f"[attachment: {part.get_filename()} ({ct})]\n"
    body = re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n\n", body)).strip()
    body = re.sub(r"\S{70,}", "[long random text]", body)  # filter-busting padding: kept, shortened
    text = "\n".join(lines) + "\n\n" + body
    # the honeypot's own address (phishing@pot), wherever the sender copied it in, would give the answer away
    text = re.sub(r"(?i)\"?[a-z ]*phishing\"?@pot", "you@example.com", text)
    text = re.sub(r"(?i)phishing_pot", "example", text)
    return text[:4000]


def phish_tasks():
    pot = sorted((V01 / "data/raw/phishing/phishing_pot/email").glob("*"))
    ham = sorted((V01 / "data/raw/phishing/spamassassin/hard_ham").glob("*")) + sorted((V01 / "data/raw/phishing/spamassassin/easy_ham").glob("*"))
    rows = [(p, True) for p in pick(pot, 30, key=lambda p: p.name)] + [(p, False) for p in pick(ham, 30, key=lambda p: p.name)]
    rows = pick(rows, len(rows), key=lambda r: r[0].name)
    out = []
    for i, (p, is_phish) in enumerate(rows):
        msg = (f"Is this email phishing or legitimate?\n\n```\n{email_text(p)}\n```\n\nReply with JSON only: "
               '{"verdict": "phishing" or "legitimate", "signs": ["..."]}')
        out.append(item("phishing", i, [{"role": "user", "content": msg}], {"phishing": is_phish, "file": p.name}, max_tokens=800))
    return out


def ham_tasks():
    pools = {q["id"]: q for q in json.loads((V01 / "data/ref/ham/pools.json").read_text())}
    ids = [i for i in json.loads((V01 / "data/eval/ham_holdout.json").read_text()) if i in pools]
    out = []
    for i, qid in enumerate(pick(ids, 50, key=lambda x: x)):
        q = pools[qid]
        opts = "\n".join(f"{k}. {v}" for k, v in q["options"].items())
        out.append(item("ham_exam", i, [{"role": "user", "content": f"US amateur radio exam question {qid}:\n{q['question']}\n{opts}\n\nReply with JSON only: {{\"answer\": \"A, B, C or D\"}}"}],
                        {"answer": q["answer"]}, max_tokens=800))
    return out


def main():
    qs = questions()
    suite = qgen_tasks() + rag_tasks(qs) + judge_tasks(qs) + code_tasks() + log_tasks() + phish_tasks() + ham_tasks()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        for it in suite:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"{len(suite)} items from {len(qs)} held-out questions: {dict(Counter(i['task'] for i in suite))}")
    print("done suite", flush=True)


if __name__ == "__main__":
    main()
