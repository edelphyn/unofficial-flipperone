#!/usr/bin/env python3
"""Phishing / malicious-content samples: the user asks about an email, link, web page or file;
the assistant calls `inspect_suspicious`; the REAL tool result follows; the teacher (Inkling) writes
only the final answer.

Sources (see docs/DATA_SOURCES.md; licenses checked 2026-12-04):
  email/phish   Nazario phishing corpus (CC BY 4.0), recipient and personal details scrubbed
  email/*       teacher-written emails: legitimate (newsletters, receipts, real password resets,
                shipping notices, internal mail...) and modern phishing lures, labeled by design
  url/*         pirocheto/phishing-url (CC BY 4.0; Hannousse & Yahiouche 2021), both labels
  page/phish    nyuuzyou/phishing-snapshots (CC0): real phishing pages, HTML only
  page/legit    teacher-written login/account pages for real services on their official domains
  file/*        harmless look-alike attachments from scripts/build_lab_samples.py, analyzed for real
                in the Debian lab container (flab-deb-phish)
Never used for training: phishing_pot (CC BY-NC), SpamAssassin, Enron, private sets: local
evaluation only (scripts/eval_phish.py).

The label decides; the teacher never does. An answer is rejected (never patched) if its first line
isn't the label's verdict, if it names a domain or address that is in neither the user's message
nor the tool result, if it mentions the label/dataset, or if its length is off. Items whose
evidence doesn't support their label are skipped before the teacher sees them (a "phishing" URL
with no warning sign at all, a "legitimate" one with strong signs), so the model is never taught to
claim reasons it can't see.

  envs/train/bin/python scripts/gen_phish.py --url http://127.0.0.1:8090 --plan default
Output: data/gen_phish/phish.jsonl (+ .rejects.jsonl, emails.jsonl, pages.jsonl). Resumable.
"""
import argparse
import concurrent.futures as cf
import glob
import hashlib
import json
import mailbox
import random
import re
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
sys.argv, _argv = sys.argv[:1], sys.argv
import gen_tool_data as G  # noqa: E402
sys.argv = _argv
import inspect_suspicious as S  # noqa: E402
import shell_tools  # noqa: E402

RAW = ROOT / "data/raw/phishing"
OUT_DIR = ROOT / "data/gen_phish"
OUT = OUT_DIR / "phish.jsonl"
lock = threading.Lock()

PLAN = {"email/nazario": 450, "email/gen_phish": 200, "email/gen_legit": 450,
        "url/phish": 300, "url/legit": 300, "page/phish": 300, "page/gen_legit": 150, "file/lab": 260}
LEARN_SHARE = 0.4

VERDICTS = {
    "phish": r"(likely |almost certainly |this is |this looks like |looks like )?(a )?(phishing|scam|fraud|malicious|fake)",
    "legit": r"(looks |likely |this looks |appears |this appears )?(legitimate|genuine|real|safe|normal|clean|benign)",
}
LEAK = re.compile(r"\b(label(ed|led)?|dataset|ground truth|corpus|training data|the key says|nazario|"
                  r"pirocheto|snapshot)\b", re.I)
DOMAIN = re.compile(r"\b((?:[a-z0-9-]+\.)+(?:[a-z]{2,24}))\b", re.I)
NOT_DOMAINS = {"e.g", "i.e", "etc", "vs"}

# --- user requests --------------------------------------------------------------------------
ASK = {
    "email_paste": ["Is this email legit?\n\n{x}", "Got this in my inbox, is it phishing?\n\n{x}",
                    "Can you check this email for me?\n\n{x}", "{x}\n\nSafe to click the link in this?",
                    "My boss forwarded me this, real or scam?\n\n{x}", "Check this message:\n\n{x}",
                    "Should I trust this email?\n\n{x}", "Phishing or not?\n\n{x}"],
    "email_path": ["I saved a suspicious email to {p}. Is it phishing?", "Check the email at {p}",
                   "Can you look at {p}? I think it's a scam.", "Is the message in {p} legit? It has an attachment.",
                   "Analyze {p} for me, I almost clicked it."],
    "url": ["Is this link safe? {x}", "Someone sent me {x} - legit?", "Should I open {x}?", "check this url {x}",
            "Is {x} a phishing site?", "Got a text with this link: {x}. Real?", "{x}\nsafe or not?"],
    "page": ["I opened {x} and it's asking me to log in. Is it real?", "Can you check the page at {x}?",
             "Is {x} a legit login page?", "This page wants my password: {x}. Trustworthy?",
             "Look at {x} for me, does it look like phishing?"],
    "file": ["I got an attachment, saved it to {p}. Is it safe to open?", "Check {p} before I open it",
             "Is {p} malicious?", "Someone emailed me {n}, it's at {p}. Safe?", "Scan {p} for me",
             "Can you look at {p}? It came with an invoice email."],
}
LEARN_CUE = ["\n\nExplain what gives it away, I want to learn to spot these.",
             "\n\nWalk me through how you can tell.", "\n\nTeach me what to look for.",
             "\n\nPlease explain your reasoning in detail."]
PRE_CALL = {"email": ["Let me check it.", "I'll inspect the headers and links.", "Checking the email.", ""],
            "url": ["I'll check the link without opening it.", "Let me inspect that link.", ""],
            "page": ["I'll fetch the page (no scripts run) and check it.", "Let me look at that page.", ""],
            "file": ["I'll inspect it statically, without opening it.", "Let me check the file.", ""]}


def h01(*parts):
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def pick(lst, *key):
    return lst[int(h01(*key) * len(lst))]


# --- scrubbing (Nazario): recipients and people's names out, attack infrastructure kept -------
FIRST = ["alex", "sam", "jordan", "taylor", "casey", "morgan", "riley", "jamie", "drew", "robin"]
GENERIC_LOCAL = re.compile(r"^(no-?reply|do-?not-?reply|support|admin|info|service|services|security|"
                           r"account|accounts|billing|help|notification|notifications|alert|alerts|mail|"
                           r"mailer|postmaster|webmaster|update|team|hr|it|helpdesk|verify|customer)", re.I)


def decode_text_parts(raw):
    """Text parts sent as base64 / quoted-printable are decoded, so the scrubber sees their words."""
    import email as _e
    msg = _e.message_from_string(raw)
    for part in msg.walk():
        if part.is_multipart() or part.get_content_maintype() != "text":
            continue
        cte = (part.get("Content-Transfer-Encoding") or "").lower()
        if cte not in ("base64", "quoted-printable"):
            continue
        data = part.get_payload(decode=True) or b""
        text = data.decode(part.get_content_charset() or "utf-8", "replace")
        del part["Content-Transfer-Encoding"]
        part["Content-Transfer-Encoding"] = "8bit"
        part.set_payload(text)
    return msg.as_string()


RESIDUE = re.compile(r"(?i)monkey|nazario|bW9ua2V5|W9ua2V5|1vbmtleS|am9zZU|jose")


def scrub(raw, key):
    """Returns the scrubbed message, or None if a trace of the recipient survives (dropped)."""
    import base64
    name = pick(FIRST, "nm", key)
    rcpt = f"{name}@example.org"
    raw = decode_text_parts(raw)
    for orig in ("jose@monkey.org", "jose.nazario@monkey.org"):
        for enc in (base64.b64encode, base64.urlsafe_b64encode):
            raw = raw.replace(enc(orig.encode()).decode().rstrip("="), enc(rcpt.encode()).decode().rstrip("="))
    raw = re.sub(r"(?i)[\w.+-]+(@|%40|=40|&#64;)monkey\.org", rcpt, raw)
    raw = re.sub(r"(?i)monkey\.org", "example.org", raw)
    raw = re.sub(r"(?i)\b(jose|nazario)\b", name.title(), raw)
    raw = re.sub(r"(?im)^(Delivered-To|X-Original-To|Envelope-To|X-Envelope-To):.*\n(?:[ \t].*\n)*", "", raw)
    raw = re.sub(r"(?i)\bfor <[^>]+>", f"for <{rcpt}>", raw)

    def sender(m):  # compromised accounts are real people: keep the domain, pseudonymize the person
        local, dom = m.group(1), m.group(2)
        if GENERIC_LOCAL.match(local) or dom.lower() == "example.org":
            return m.group(0)
        return f"user{int(h01('snd', local, key) * 9000) + 1000}@{dom}"
    raw = re.sub(r"\b([\w.+-]{2,64})@((?:[\w-]+\.)+[a-z]{2,24})\b", sender, raw)
    return None if RESIDUE.search(raw) else raw


B64_TOKEN = re.compile(r"[A-Za-z0-9+/_-]{12,}={0,2}")
ADDR = re.compile(r"[\w.+-]{1,64}(?:@|%40|&#64;|=40)(?:[\w-]+\.)+[a-z]{2,24}", re.I)


def _b64_addrs(text):
    """Base64 tokens that decode to something containing an email address (kits put the
    victim's address in URLs and hidden fields this way)."""
    import base64
    hits = []
    for t in set(B64_TOKEN.findall(text)):
        for dec in (base64.b64decode, base64.urlsafe_b64decode):
            try:
                d = dec(t + "=" * (-len(t) % 4)).decode("utf-8")
            except Exception:  # noqa: BLE001
                continue
            if ADDR.search(d):
                hits.append(t)
                break
    return hits


def scrub_page(html_text, url, key):
    """Victims' addresses out of a phishing page and its URL (plain, encoded, base64); None if any
    trace survives."""
    import base64
    ph = f"{pick(FIRST, 'nm', key)}@example.org"
    b64 = base64.b64encode(ph.encode()).decode()
    out = []
    for t in (url, html_text):
        for tok in _b64_addrs(t):
            t = t.replace(tok, b64)
        t = ADDR.sub(ph, t)
        out.append(t)
    url2, html2 = out
    if [a for a in ADDR.findall(url2 + html2) if a != ph] or [t for t in _b64_addrs(url2 + html2) if t != b64]:
        return None
    return html2, url2


def strip_attachments(raw):
    """For pasted emails: drop base64 payloads (a user pasting an email doesn't paste those)."""
    return re.sub(r"(?s)(Content-Transfer-Encoding:\s*base64\s*\n\s*\n)([A-Za-z0-9+/=\s]{200,}?)(\n--)",
                  r"\1[attachment data not shown]\3", raw)


# --- sources ----------------------------------------------------------------------------------
def nazario_items(n, rng):
    files = sorted(glob.glob(str(RAW / "nazario/phishing-20*")))  # 2015-2025, modern lures first
    msgs, seen = [], set()
    for f in files:
        for m in mailbox.mbox(f):
            try:
                raw = m.as_string()
            except Exception:  # noqa: BLE001
                continue
            subj = str(m.get("Subject") or "")[:60]
            frm = re.sub(r".*@", "", str(m.get("From") or ""))[:40]
            if not m.get("From") or len(raw) > 400_000 or (subj, frm) in seen:
                continue
            seen.add((subj, frm))
            msgs.append((Path(f).name, raw))
    rng.shuffle(msgs)
    out = []
    for i, (f, raw) in enumerate(msgs[: n * 2]):
        key = hashlib.sha1(raw[:5000].encode("utf-8", "replace")).hexdigest()[:12]
        clean = scrub(raw, key)
        if clean is None:
            continue
        out.append({"id": f"nz-{key}", "kind": "email", "label": "phish", "src": f"nazario/{f}",
                    "raw": clean})
    return out


def url_items(label, n, rng):
    import pandas as pd
    df = pd.concat(pd.read_parquet(RAW / f"hf/phishing-url/data/{s}.parquet") for s in ("train", "test"))
    df = df[df.status == ("phishing" if label == "phish" else "legitimate")]
    urls = list(df.url)
    rng.shuffle(urls)
    out = []
    for u in urls:
        r = S.analyze_url(u)
        strong = bool(r["flags"]) or any(i["strength"] == "strong" for i in r.get("imitates", []))
        if (label == "phish" and not strong) or (label == "legit" and strong):
            continue  # evidence doesn't support the label from the link alone
        out.append({"id": "url-" + hashlib.sha1(u.encode()).hexdigest()[:12], "kind": "url", "label": label,
                    "src": "pirocheto/phishing-url", "target": u})
        if len(out) >= n:
            break
    return out


def page_items(n, rng):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(str(RAW / "hf/phishing-snapshots/data/*.parquet")))
    rng.shuffle(files)
    out, seen = [], set()
    per_file = n // len(files) + 3  # spread over the whole collection (files cluster by brand)
    for f in files:
        took = 0
        t = pq.read_table(f, columns=["url", "html", "domain"]).to_pandas()
        for row in t.sample(frac=1, random_state=rng.randint(0, 1 << 30)).itertuples():
            if not isinstance(row.html, str) or not isinstance(row.url, str) or len(row.html) < 800 or row.domain in seen:
                continue
            r = S.analyze_page(row.html, page_url=row.url)
            if not r.get("forms") or not r["flags"]:
                continue  # takedown notices, parked pages, error pages: no phishing evidence left
            if re.search(r"(?i)(suspended|access denied|not found|account has been|bandwidth|cap exceeded)",
                         r.get("title", "") + r.get("text_excerpt", "")[:300]):
                continue
            key = hashlib.sha1(row.url.encode()).hexdigest()[:12]
            sc = scrub_page(row.html[:400_000], row.url, key)
            if sc is None:
                continue
            seen.add(row.domain)
            out.append({"id": "pg-" + key, "kind": "page", "label": "phish",
                        "src": "nyuuzyou/phishing-snapshots", "target": sc[1], "html": sc[0]})
            took += 1
            if len(out) >= n:
                return out
            if took >= per_file:
                break
    return out


def file_items(n):
    man = ROOT / "data/lab_samples/manifest.jsonl"
    out = []
    for l in man.open():
        m = json.loads(l)
        out.append({"id": "file-" + m["id"], "kind": "file", "label": "phish" if m["looks_malicious"] else "legit",
                    "src": "lab_samples", "file": m["file"], "signs": m["signs"]})
    return out[:n]


# --- teacher-written emails and pages --------------------------------------------------------
LEGIT_EMAIL_KINDS = [
    "order confirmation from an online store", "shipping notification with a tracking link",
    "monthly newsletter from a software project", "password reset the user actually requested",
    "two-factor login code", "invoice from a SaaS vendor the company uses", "bank statement ready notice",
    "calendar invitation from a coworker", "internal IT maintenance announcement",
    "GitHub pull request notification", "receipt from a ride-share trip", "flight check-in reminder",
    "school or university announcement", "doctor's appointment reminder", "utility bill notice",
    "conference registration confirmation", "subscription renewal notice", "security alert about a "
    "new sign-in that the user recognizes", "colleague sharing a document link on the company's own drive",
    "mailing-list digest"]
PHISH_EMAIL_KINDS = [
    "MFA fatigue / 'approve this sign-in' lure", "QR code to 're-verify' an account", "fake DocuSign "
    "envelope", "fake voicemail notification with an HTML attachment", "CEO asking for gift cards",
    "vendor 'updated bank details' (business email compromise)", "fake parcel customs fee",
    "fake Microsoft 365 password expiry", "fake HR 'updated policy, sign in to read'", "fake invoice with a "
    "disguised attachment", "crypto wallet 'security upgrade'", "fake shared document on a free hosting site",
    "tax refund lure", "account suspended, verify within 24 hours", "fake job offer asking for personal data",
    "fake IT helpdesk mailbox quota warning"]

EMAIL_PROMPT = """Write one realistic raw email (RFC 5322 headers, a blank line, then a plain-text body) \
for a security training dataset. Scenario: {scenario}.
{guidance}
Headers to include: Return-Path, Received (2-3 hops, oldest last, with IPs from documentation ranges \
192.0.2.0/24, 198.51.100.0/24 or 203.0.113.0/24), Authentication-Results, From (with display name), \
To ({to}), Subject, Date (2026), Message-ID, MIME-Version, Content-Type: text/plain; charset=utf-8.
The recipient is a fictional person; never use real people's names or addresses. Body: 60-220 words, \
natural for this kind of email, with at most 3 links written out in full. Output ONLY the raw email."""

GUIDE_LEGIT = ("It is a genuine email from {org}, sent from their real domain {dom} (links go to {dom} or its "
               "real subdomains). SPF, DKIM and DMARC pass for {dom}. Nothing suspicious about it.")
GUIDE_PHISH = ("It is a phishing email impersonating {org} (real domain {dom}). The sender uses a different "
               "domain: {fake}. Links go to {fake_link}. Authentication: {auth}. Make it convincing, the way "
               "real phishing is; no obvious spelling mistakes unless natural.")

PAGE_PROMPT = """Write the HTML of {org}'s genuine sign-in page as served at {url} (a simplified but \
realistic version: title, logo alt text, a sign-in form posting to a path on {host}, links to help \
and privacy pages on {host}, a footer). No external scripts, no real tracking code. 40-120 lines. \
Output ONLY the HTML."""

ORGS = [("PayPal", "paypal.com"), ("Microsoft", "microsoft.com"), ("Google", "google.com"),
        ("Amazon", "amazon.com"), ("Netflix", "netflix.com"), ("Dropbox", "dropbox.com"),
        ("GitHub", "github.com"), ("DocuSign", "docusign.com"), ("Chase", "chase.com"),
        ("Wells Fargo", "wellsfargo.com"), ("Apple", "apple.com"), ("LinkedIn", "linkedin.com"),
        ("Coinbase", "coinbase.com"), ("FedEx", "fedex.com"), ("DHL", "dhl.com"), ("USPS", "usps.com"),
        ("Slack", "slack.com"), ("Zoom", "zoom.us"), ("Adobe", "adobe.com"), ("Okta", "okta.com"),
        ("Acme Corp (the user's employer)", "acme-corp.example"), ("Northwind Bank", "northwindbank.example"),
        ("Contoso IT", "contoso.example"), ("City Utilities", "cityutilities.example")]
FAKE_TLDS = ["com", "net", "co", "info", "online", "support", "top", "xyz", "live", "app"]


def fake_domain(dom, rng):
    base = dom.split(".")[0]
    style = rng.randrange(6)
    if style == 0:
        return f"{base}-{rng.choice(['secure', 'account', 'verify', 'support', 'login'])}.{rng.choice(FAKE_TLDS)}"
    if style == 1:
        i = rng.randrange(len(base))
        sw = {"o": "0", "l": "1", "i": "l", "e": "3", "a": "4", "m": "rn"}.get(base[i], base[i] * 2)
        return base[:i] + sw + base[i + 1:] + "." + rng.choice(["com", "net", "co"])
    if style == 2:
        return f"{base}.{rng.choice(['account-review', 'secure-login', 'id-verify'])}.{rng.choice(FAKE_TLDS)}"
    if style == 3:
        return f"mail{rng.randint(2, 99)}.{rng.choice(['web-host', 'fastsend', 'bulkmailer'])}.{rng.choice(FAKE_TLDS)}"
    if style == 4:
        return f"{rng.choice(['notify', 'alerts', 'service'])}-{base}{rng.randint(1, 99)}.{rng.choice(FAKE_TLDS)}"
    return f"{base}{rng.choice(['help', 'center', 'pay', 'team'])}.{rng.choice(FAKE_TLDS)}"


def gen_email(url, item, rng):
    org, dom = rng.choice(ORGS)
    to = f"{pick(FIRST, 'to', item['id'])}@{rng.choice(['example.org', 'example.net', 'acme-corp.example'])}"
    if item["label"] == "legit":
        scen = rng.choice(LEGIT_EMAIL_KINDS)
        guide = GUIDE_LEGIT.format(org=org, dom=dom)
    else:
        scen = rng.choice(PHISH_EMAIL_KINDS)
        fake = fake_domain(dom, rng)
        link = rng.choice([fake, fake_domain(dom, rng), f"{rng.choice(['sites.google.com', 'forms.gle', 'web.app', 'pages.dev', 'r2.dev', 'bit.ly'])}"])
        auth = rng.choice(["SPF and DKIM pass for the fake domain (attackers set them up), DMARC none",
                           "SPF softfail, DKIM none, DMARC fail", "no DKIM, SPF pass for a bulk-mail host",
                           "SPF fail and DMARC fail for the impersonated domain"])
        guide = GUIDE_PHISH.format(org=org, dom=dom, fake=fake, fake_link=link, auth=auth)
    msg = G.chat(url, [{"role": "user", "content": EMAIL_PROMPT.format(scenario=f"{scen} ({org})",
                                                                        guidance=guide, to=to)}],
                 max_tokens=2500, temperature=0.9, effort="low")
    raw = (msg.get("content") or "").strip().strip("`").strip()
    raw = re.sub(r"^(email|text|eml)\n", "", raw)
    if not re.search(r"(?im)^From:", raw) or not re.search(r"(?im)^Subject:", raw) or "\n\n" not in raw:
        return None
    fdom = S.analyze_email(raw)["from"]["domain"]
    if item["label"] == "legit" and S.registered_domain(fdom) != S.registered_domain(dom):
        return None
    if item["label"] == "phish" and S.registered_domain(fdom) == S.registered_domain(dom):
        return None
    item.update(raw=raw, org=org, scenario=scen)
    return item


def gen_page(url, item, rng):
    org, dom = rng.choice([o for o in ORGS if not o[1].endswith(".example")])
    host = rng.choice([f"login.{dom}", f"accounts.{dom}", f"www.{dom}", f"signin.{dom}", f"id.{dom}"])
    page_url = f"https://{host}/{rng.choice(['', 'login', 'signin', 'auth/login', 'account/sign-in'])}"
    msg = G.chat(url, [{"role": "user", "content": PAGE_PROMPT.format(org=org, url=page_url, host=host)}],
                 max_tokens=3000, temperature=0.8, effort="low")
    h = (msg.get("content") or "").strip()
    h = re.sub(r"^```\w*\n|\n```$", "", h)
    if "<form" not in h.lower():
        return None
    item.update(target=page_url, html=h, org=org)
    return item


# --- the answer -------------------------------------------------------------------------------
ANSWER_PROMPT = """You are the assistant on a Flipper One (pocket Debian Linux computer). Below is the \
user's request, your tool call and the tool's real result. Write your final reply to the user.

Known fact (use it, never mention how it is known): this {thing} is {truth}.

Rules:
- First line: a short verdict starting with {verdict_hint}.
- Base every reason on evidence visible in the user's message or the tool result (sender, \
authentication, domains, links, forms, file structure, wording). Never invent domains, addresses, \
numbers or findings. If the evidence is thin, say how confident you are.
- {style}
- End with what to do (for phishing/malicious: don't click/open/enter anything, report it, verify \
through the official site or app typed in yourself, delete; for legitimate: it looks fine, with any \
sensible caution).
- Plain text with at most a short list; no headings, no tables.

USER:
{user}

TOOL CALL: inspect_suspicious {args}

TOOL RESULT:
{result}"""
STYLE_RESULT = "Keep it short: the verdict plus the 2-4 strongest signs, 40-110 words in total."
STYLE_LEARN = ("The user wants to learn: explain each warning sign (or each reassuring sign) and why it "
               "matters, and how they could check it themselves next time, 130-330 words.")


def check(item, text, user, result):
    lines = [l for l in text.strip().splitlines() if l.strip()]
    if not lines:
        return "empty"
    first = re.sub(r"[*_#>`]", "", lines[0]).strip().lower()
    want = item["label"]
    other = "legit" if want == "phish" else "phish"
    if not re.match(r"(verdict:\s*)?" + VERDICTS[want], first):
        return f"verdict line doesn't say {want}: {first[:60]}"
    if want == "legit" and re.match(r"(verdict:\s*)?" + VERDICTS[other], first):
        return "verdict contradicts label"
    if LEAK.search(text):
        return "mentions the label/dataset"
    words = len(text.split())
    lo, hi = (35, 150) if item["mode"] == "result" else (110, 420)
    if not lo <= words <= hi:
        return f"length {words} words ({item['mode']})"
    seen = (user + "\n" + result).lower()
    for d in DOMAIN.findall(text):
        d = d.lower().rstrip(".")
        if d in NOT_DOMAINS or re.fullmatch(r"[\d.]+", d) or d.split(".")[-1] in (
                "pdf", "exe", "lnk", "zip", "html", "htm", "js", "hta", "svg", "txt", "eml", "docx", "doc",
                "xlsx", "xls", "scr", "iso", "msi", "png", "jpg", "ps1", "vbs", "py", "sh"):
            continue
        if d not in seen:
            return f"names {d}, which is in neither the message nor the tool result"
    return None


def build(item, url, ex, rng):
    kind, uid = item["kind"], item["id"]
    learn = h01("mode", uid) < LEARN_SHARE
    item["mode"] = "learn" if learn else "result"
    fetch = None
    if kind == "email":
        pasted = len(strip_attachments(item["raw"])) < 6000 and "Content-Disposition: attachment" not in item["raw"]
        if pasted:
            shown = strip_attachments(item["raw"])
            user = pick(ASK["email_paste"], "ask", uid).format(x=shown)
            target = shown
        else:
            p = f"/root/mail/{pick(['suspicious', 'message', 'invoice', 'urgent', 'mail'], 'p', uid)}_{uid[-6:]}.eml"
            user = pick(ASK["email_path"], "ask", uid).format(p=p)
            target = p
        result = S.inspect(ex, "email", item["raw"])
    elif kind == "url":
        target = item["target"]
        user = pick(ASK["url"], "ask", uid).format(x=target)
        result = S.inspect(ex, "url", target)
    elif kind == "page":
        target = item["target"]
        user = pick(ASK["page"], "ask", uid).format(x=target)
        result = S.inspect(ex, "page", target, fetch=lambda _u: item["html"])
    else:
        name = Path(item["file"]).name
        target = f"/root/{pick(['Downloads', 'mail/attachments', 'Desktop', 'tmp'], 'dir', uid)}/{name}"
        ex.write_file(target, (ROOT / "data/lab_samples" / item["file"]).read_bytes())
        user = pick(ASK["file"], "ask", uid).format(p=target, n=name)
        result = S.inspect(ex, "file", target)
        result.pop("sha256", None) if h01("sha", uid) < 0.3 else None
    if learn:
        user += pick(LEARN_CUE, "cue", uid)
    res_json = json.dumps(result, ensure_ascii=False)
    if len(res_json) > 9000:  # keep within the device context budget: shorten the body excerpt
        result["body_excerpt"] = result.get("body_excerpt", "")[:600]
        result["links"] = result.get("links", [])[:6]
        res_json = json.dumps(result, ensure_ascii=False)
    args = {"kind": kind, "target": target}
    thing = {"email": "email", "url": "link", "page": "web page", "file": "file"}[kind]
    truth = ("a phishing " + thing if kind != "file" else "a malicious-looking attachment") \
        if item["label"] == "phish" else "legitimate"
    hint = '"Likely phishing" or "This is phishing" (or "Likely malicious" for a file)' \
        if item["label"] == "phish" else '"Looks legitimate" (or "Looks safe" / "Looks clean" for a file)'
    prompt = ANSWER_PROMPT.format(thing=thing, truth=truth, verdict_hint=hint,
                                  style=STYLE_LEARN if learn else STYLE_RESULT, user=user,
                                  args=json.dumps(args)[:300], result=res_json)
    err, text = None, None
    for _ in range(2):
        msg = G.chat(url, [{"role": "user", "content": prompt}], max_tokens=3000, temperature=0.5,
                     effort="medium")
        text = (msg.get("content") or "").strip()
        err = check(item, text, user, res_json)
        if err is None:
            break
        prompt += f"\n\nYour previous reply was rejected ({err}). Write it again."
    pre = pick(PRE_CALL[kind], "pre", uid)
    messages = [{"role": "system", "content": G.SYSTEM_RUNTIME}, {"role": "user", "content": user},
                {"role": "assistant", "content": pre, "tool_calls": [{"type": "function", "function": {
                    "name": "inspect_suspicious", "arguments": args}}]},
                {"role": "tool", "name": "inspect_suspicious", "content": res_json},
                {"role": "assistant", "content": text}]
    return err, {"id": uid, "category": "phish", "kind": kind, "label": item["label"], "mode": item["mode"],
                 "src": item["src"], "messages": messages}


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every PLAN count")
    ap.add_argument("--only", default="", help="comma list of PLAN keys")
    ap.add_argument("--container", default="flab-deb-phish")
    ap.add_argument("--out", default=str(ROOT / "data/gen_phish/phish.jsonl"))
    a = ap.parse_args()
    OUT = Path(a.out)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random("phish")
    plan = {k: max(1, round(v * a.scale)) for k, v in PLAN.items() if not a.only or k in a.only.split(",")}
    done = {json.loads(l)["id"] for l in OUT.open()} if OUT.exists() else set()
    ex = shell_tools.PodmanExec(a.container)
    items = []
    if "email/nazario" in plan:
        items += nazario_items(plan["email/nazario"], rng)[: plan["email/nazario"]]
    for lab in ("phish", "legit"):
        if f"url/{lab}" in plan:
            items += url_items(lab, plan[f"url/{lab}"], rng)
    if "page/phish" in plan:
        items += page_items(plan["page/phish"], rng)
    if "file/lab" in plan:
        items += file_items(plan["file/lab"])
    for key, lab in (("email/gen_phish", "phish"), ("email/gen_legit", "legit"), ("page/gen_legit", "legit")):
        for i in range(plan.get(key, 0)):
            items.append({"id": f"{key.replace('/', '-')}-{i:04d}", "kind": key.split("/")[0], "label": lab,
                          "src": "teacher", "pending": key})
    todo = [it for it in items if it["id"] not in done]
    print(f"phish: {len(done)} done, {len(todo)} to do; plan {plan}", flush=True)
    stats = {"ok": len(done), "rej": 0}
    rej = OUT.with_suffix(".rejects.jsonl")

    def work(it):
        r = random.Random(it["id"])
        try:
            if it.get("pending", "").startswith("email"):
                it = gen_email(a.url, it, r)
            elif it.get("pending", "").startswith("page"):
                it = gen_page(a.url, it, r)
            if it is None:
                raise ValueError("teacher-written source unusable")
            err, rec = build(it, a.url, ex, r)
        except Exception as e:  # noqa: BLE001
            err, rec = f"exception {type(e).__name__}: {str(e)[:120]}", None
        with lock:
            if err is None:
                stats["ok"] += 1
                with OUT.open("a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            else:
                stats["rej"] += 1
                with rej.open("a") as f:
                    f.write(json.dumps({"id": it["id"] if it else "?", "error": err,
                                        "text": rec["messages"][-1]["content"] if rec else None},
                                       ensure_ascii=False) + "\n")
            print(f"[{stats['ok']} ok, {stats['rej']} rejected] {it['id'] if it else '?'}: "
                  f"{'OK' if err is None else err}", flush=True)

    with cf.ThreadPoolExecutor(a.workers) as exe:
        list(exe.map(work, todo))
    print("done", stats, flush=True)


if __name__ == "__main__":
    main()
