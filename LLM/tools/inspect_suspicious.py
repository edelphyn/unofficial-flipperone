#!/usr/bin/env python3
"""`inspect_suspicious`: facts about a suspicious email, link, web page or file, for the assistant to
reason from (it never decides "phishing or not" itself; the model does, from these facts).

  kind=email  raw message (headers + body) or a path to an .eml file
  kind=url    a link; it is NOT visited
  kind=page   a path to saved HTML, raw HTML, or a URL whose HTML is downloaded once (scripts are
              never run, nothing is submitted)
  kind=file   a path to a file on the device; static analysis only (nothing is opened or executed)

Email, URL and page analysis are pure Python (standard library). File analysis runs the usual Debian
tools through an executor (file, sha256sum, exiftool, olevba, pdfid, 7z, lnkinfo, strings) and
reports a tool as missing rather than failing.

Result contract (data/tools/result_formats.json): a JSON object with "kind" plus kind-specific
fields; lists are capped so a result stays within the device's context budget.
"""
import email
import email.policy
import hashlib
import html
import ipaddress
import json
import re
import shlex
import unicodedata
import urllib.parse
from pathlib import Path

OUT_DIR = "/root/.assistant/out"
MAX_URLS = 10

# Commonly impersonated brands and their real registered domains.
BRANDS = {
    "paypal": ["paypal.com", "paypal.me"], "apple": ["apple.com", "icloud.com"],
    "icloud": ["icloud.com", "apple.com"], "microsoft": ["microsoft.com", "live.com", "office.com",
    "microsoftonline.com", "outlook.com", "sharepoint.com", "onedrive.com"],
    "office365": ["office.com", "microsoft.com"], "outlook": ["outlook.com", "live.com", "office.com"],
    "onedrive": ["onedrive.com", "live.com", "microsoft.com"], "sharepoint": ["sharepoint.com"],
    "google": ["google.com", "gmail.com", "youtube.com"], "gmail": ["gmail.com", "google.com"],
    "amazon": ["amazon.com", "amazon.co.uk", "amazon.de", "amazon.ca", "amazon.in", "amazon.fr",
    "amazon.co.jp", "amazon.es", "amazon.it", "amazon.com.au", "amazonaws.com"],
    "netflix": ["netflix.com"], "facebook": ["facebook.com", "fb.com", "meta.com"],
    "instagram": ["instagram.com"], "whatsapp": ["whatsapp.com", "whatsapp.net"],
    "meta": ["meta.com", "facebook.com"], "linkedin": ["linkedin.com"], "twitter": ["twitter.com", "x.com"],
    "docusign": ["docusign.com", "docusign.net"], "dropbox": ["dropbox.com"], "adobe": ["adobe.com"],
    "dhl": ["dhl.com", "dhl.de"], "fedex": ["fedex.com"], "ups": ["ups.com"], "usps": ["usps.com"],
    "royalmail": ["royalmail.com"], "chase": ["chase.com"], "wellsfargo": ["wellsfargo.com"],
    "bankofamerica": ["bankofamerica.com"], "citibank": ["citi.com", "citibank.com"],
    "hsbc": ["hsbc.com", "hsbc.co.uk"], "barclays": ["barclays.co.uk", "barclays.com"],
    "americanexpress": ["americanexpress.com"], "amex": ["americanexpress.com"],
    "capitalone": ["capitalone.com"], "coinbase": ["coinbase.com"], "binance": ["binance.com"],
    "metamask": ["metamask.io"], "steam": ["steampowered.com", "steamcommunity.com"],
    "roblox": ["roblox.com"], "discord": ["discord.com", "discord.gg", "discordapp.com"],
    "telegram": ["telegram.org", "t.me"], "zoom": ["zoom.us", "zoom.com"], "slack": ["slack.com"],
    "github": ["github.com"], "yahoo": ["yahoo.com", "yahoo.co.uk", "yahoo.co.jp", "yahoo.fr", "yahoo.de", "yahoogroups.com"], "aol": ["aol.com"], "ebay": ["ebay.com"],
    "walmart": ["walmart.com"], "costco": ["costco.com"], "irs": ["irs.gov"], "hmrc": ["gov.uk"],
    "spotify": ["spotify.com"], "booking": ["booking.com"], "airbnb": ["airbnb.com"],
    "verizon": ["verizon.com"], "att": ["att.com"], "tmobile": ["t-mobile.com"],
    "comcast": ["comcast.com", "comcast.net", "xfinity.com"], "xfinity": ["xfinity.com"], "intuit": ["intuit.com"],
    "quickbooks": ["intuit.com"], "salesforce": ["salesforce.com"], "okta": ["okta.com"],
    "wetransfer": ["wetransfer.com"], "norton": ["norton.com"], "mcafee": ["mcafee.com"],
    "visa": ["visa.com"], "mastercard": ["mastercard.com"], "venmo": ["venmo.com"],
    "cashapp": ["cash.app"], "zelle": ["zellepay.com"], "stripe": ["stripe.com"],
}
TWO_PART_SUFFIXES = {"co.uk", "org.uk", "gov.uk", "ac.uk", "com.au", "net.au", "org.au", "co.jp",
                     "co.nz", "co.in", "com.br", "com.mx", "co.za", "com.tr", "com.cn", "com.sg",
                     "co.kr", "com.ar", "com.co", "com.my", "com.ph", "com.vn", "co.id"}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rebrand.ly",
              "cutt.ly", "shorturl.at", "rb.gy", "tiny.cc", "s.id", "t.ly", "bl.ink", "lnkd.in"}
# Free hosting / form / file-sharing services phishing pages often live on.
FREE_HOSTS = {"weebly.com", "wixsite.com", "000webhostapp.com", "firebaseapp.com", "web.app",
              "pages.dev", "netlify.app", "vercel.app", "github.io", "glitch.me", "herokuapp.com",
              "blogspot.com", "sites.google.com", "forms.gle", "docs.google.com", "ipfs.io",
              "r2.dev", "workers.dev", "azurewebsites.net", "windows.net", "web.core.windows.net",
              "storage.googleapis.com", "s3.amazonaws.com", "squarespace.com", "jimdosite.com",
              "webflow.io", "framer.app", "notion.site", "typedream.app", "ngrok.io", "ngrok-free.app"}
UNCOMMON_TLDS = {"zip", "mov", "top", "xyz", "click", "link", "work", "rest", "cyou", "icu", "buzz",
                 "monster", "sbs", "cfd", "quest", "shop", "live", "support", "tk", "ml", "ga", "cf",
                 "gq", "country", "kim", "loan", "men", "date", "review", "fit", "lol", "bond"}
REDIRECT_PARAMS = {"url", "redirect", "redirect_uri", "redirect_url", "next", "target", "dest",
                   "destination", "continue", "return", "returnurl", "goto", "out", "u", "q", "r"}
EXFIL = ["api.telegram.org", "discord.com/api/webhooks", "discordapp.com/api/webhooks",
         "formspree.io", "submit-form.com", "formsubmit.co", "getform.io", "script.google.com",
         "webhook.site", "pipedream.net", "ngrok"]
RISKY_EXT = {"exe", "scr", "com", "pif", "bat", "cmd", "ps1", "vbs", "vbe", "js", "jse", "wsf", "hta",
             "lnk", "iso", "img", "vhd", "vhdx", "msi", "jar", "chm", "one", "html", "htm", "shtml",
             "svg", "docm", "xlsm", "pptm", "xlam", "dotm", "reg", "cpl", "url", "library-ms",
             "appx", "msix", "dll", "zip", "rar", "7z", "gz", "cab", "ace", "arj"}
# Words glued to a brand name in combosquats (paypalsecure, appleid-support, login-microsoft).
LURE = ("login|signin|secure|security|verify|verification|account|accounts|support|help|service|"
        "services|update|online|pay|payment|billing|wallet|auth|id|mail|webmail|portal|my|app|"
        "center|team|alert|alerts|unlock|confirm|recovery|official|customer|care|desk|web|net|us|uk")
ARCHIVES = {"zip", "rar", "7z", "gz", "cab", "ace", "arj"}  # judged by their contents instead
DOC_EXT = {"pdf": "pdf", "doc": "doc", "docx": "docx", "xls": "xls", "xlsx": "xlsx", "jpg": "jpeg",
           "jpeg": "jpeg", "png": "png", "txt": "txt", "csv": "txt", "rtf": "rtf", "gif": "gif"}
CONFUSABLE = str.maketrans({"а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
                            "і": "i", "ј": "j", "ԁ": "d", "һ": "h", "ӏ": "l", "ο": "o", "α": "a",
                            "ν": "v", "ρ": "p", "τ": "t", "ı": "i", "ɡ": "g", "0": "o", "1": "l",
                            "3": "e", "5": "s", "4": "a", "7": "t", "8": "b"})


# ---------------------------------------------------------------------------------------------
# URLs

def registered_domain(host):
    parts = host.lower().strip(".").split(".")
    if len(parts) >= 3 and (".".join(parts[-2:]) in TWO_PART_SUFFIXES or (
            len(parts[-1]) == 2 and parts[-2] in ("com", "co", "net", "org", "gov", "ac", "edu", "or", "ne"))):
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def skeleton(s):
    s = unicodedata.normalize("NFKC", s.lower()).translate(CONFUSABLE)
    return s.replace("rn", "m").replace("vv", "w").replace("cl", "d")


def edit_distance(a, b):
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def official(brand, reg):
    return reg in BRANDS[brand]


def brand_findings(host, reg, path):
    """Brands the URL imitates, and how."""
    out = []
    label = reg.split(".")[0]
    sub = host[: -len(reg)].rstrip(".") if host.endswith(reg) else ""
    words = re.split(r"[-_.]", label)
    for brand in BRANDS:
        if official(brand, reg):
            continue
        how = None
        if label == brand:
            how = f"brand name on a different domain ending (.{reg.split('.', 1)[1]})"
        elif skeleton(label) == skeleton(brand) and label != brand:
            how = "look-alike characters (homoglyphs)"
        elif len(brand) >= 5 and edit_distance(label, brand) <= (1 if len(brand) < 10 else 2):
            how = "typo of the brand name (typosquat)"
        elif label != brand and any(
                (w == brand and (len(brand) >= 5 or any(re.fullmatch(LURE, o) for o in words if o != w)))
                or (len(brand) >= 5 and w != brand and re.fullmatch(rf"(?:{LURE})?{brand}(?:{LURE})?", w))
                for w in words + [label.replace("-", "")]):
            how = "brand name combined with other words (combosquat)"
        elif brand in re.split(r"[-_.]", sub):
            how = "brand name used as a subdomain of an unrelated domain"
        elif len(brand) >= 5 and re.search(rf"\b{brand}\b", path.lower()):
            how = "brand name only in the path"
        if how:
            # Same name on another ending, or a brand word only in the path, is weak evidence:
            # brands own many endings and paths mention brands for innocent reasons.
            weak = how.startswith(("brand name on a different", "brand name only in the path"))
            out.append({"brand": brand, "real_domains": BRANDS[brand][:3], "how": how,
                        "strength": "weak" if weak else "strong"})
    return out[:3]


def analyze_url(raw):
    raw = raw.strip().strip("<>\"'")
    u = raw if re.match(r"^[a-z][a-z0-9+.-]*:", raw, re.I) else "http://" + raw
    if u.lower().startswith("data:"):
        return {"url": raw[:200], "scheme": "data", "flags": ["data: URL (content embedded in the link "
                "itself, often a full fake page)"]}
    p = urllib.parse.urlsplit(u)
    host = (p.hostname or "").lower()
    res = {"url": raw[:300], "visited": False, "scheme": p.scheme, "host": host}
    flags = []
    try:
        ipaddress.ip_address(host)
        flags.append("host is a raw IP address")
        reg = host
    except ValueError:
        reg = registered_domain(host)
    res["registered_domain"] = reg
    if "xn--" in host:
        try:
            uni = host.encode().decode("idna")
            res["unicode_host"] = uni
            flags.append(f"punycode host, displays as {uni}")
        except UnicodeError:
            flags.append("punycode host (undecodable)")
    elif any(ord(c) > 127 for c in host):
        flags.append("non-ASCII characters in host")
    if p.username or "@" in p.netloc:
        flags.append("'@' in the address: everything before it is ignored by the browser")
    if p.port and p.port not in (80, 443):
        flags.append(f"unusual port {p.port}")
    res["https"] = p.scheme == "https"  # a fact, not a flag: most phishing uses HTTPS today
    sub = host[: -len(reg)].rstrip(".") if host.endswith(reg) and host != reg else ""
    if sub.count(".") >= 2:
        flags.append(f"deep subdomain chain ({sub})")
    if reg.split(".")[-1] in UNCOMMON_TLDS:
        flags.append(f"TLD .{reg.split('.')[-1]} is cheap and common in abuse")
    if "/ipfs/" in p.path.lower() or "ipfs" in host:
        flags.append("IPFS link: content on a public peer-to-peer gateway (no owner to report to; "
                     "common for phishing pages)")
    if reg in SHORTENERS:
        flags.append("URL shortener: the real destination is hidden")
    if reg in FREE_HOSTS or any(host.endswith("." + h) or host == h for h in FREE_HOSTS):
        flags.append("hosted on a free hosting / form / storage service")
    if host.replace("xn--", "").count("-") >= 3:
        flags.append("many hyphens in host")
    if len(u) > 150:
        flags.append(f"very long URL ({len(u)} chars)")
    if re.search(r"%[0-9a-f]{2}", p.netloc, re.I):
        flags.append("percent-encoded characters in host")
    q = urllib.parse.parse_qs(p.query)
    for k, vals in q.items():
        if k.lower() in REDIRECT_PARAMS and any(re.match(r"https?:|//|www\.", v) for v in vals):
            target = urllib.parse.urlsplit(vals[0] if "://" in vals[0] else "http://" + vals[0].lstrip("/"))
            flags.append(f"redirects to another site via ?{k}= ({target.hostname})")
    if re.search(r"(login|signin|verify|account|update|secure|wallet|unlock|confirm|password|billing)",
                 host + p.path, re.I):
        res["sensitive_words"] = sorted(set(m.lower() for m in re.findall(
            r"login|signin|verify|account|update|secure|wallet|unlock|confirm|password|billing",
            host + p.path, re.I)))
    if re.search(r"\.(exe|scr|zip|iso|img|hta|msi|apk|lnk|vbs|one|rar|7z|bat|ps1)$", p.path, re.I):
        flags.append(f"links straight to a file ({p.path.rsplit('/', 1)[-1][:60]})")
    try:  # judge the name people see, not the punycode
        shown = host.encode().decode("idna") if "xn--" in host else host
    except UnicodeError:
        shown = host
    imit = brand_findings(shown, registered_domain(shown), p.path)
    if imit:
        res["imitates"] = imit
    for b in BRANDS:
        if official(b, reg):
            res["official_domain_of"] = b
            break
    res["flags"] = flags
    return res


# ---------------------------------------------------------------------------------------------
# Email

URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'()\]]+", re.I)


def _addr(v):
    name, addr = email.utils.parseaddr(v or "")
    return name, addr.lower(), addr.lower().rsplit("@", 1)[-1] if "@" in addr else ""


def _auth_results(msg):
    out = {}
    for h in msg.get_all("Authentication-Results", []) or []:
        for mech in ("spf", "dkim", "dmarc", "arc"):
            m = re.search(rf"\b{mech}=(\w+)", str(h), re.I)
            if m and mech not in out:
                out[mech] = m.group(1).lower()
        m = re.search(r"header\.d=([\w.-]+)", str(h), re.I)
        if m:
            out.setdefault("dkim_domain", m.group(1).lower())
        m = re.search(r"smtp\.mailfrom=[^@\s;]*@?([\w.-]+)", str(h), re.I)
        if m:
            out.setdefault("spf_domain", m.group(1).lower())
    rs = msg.get("Received-SPF")
    if rs and "spf" not in out:
        out["spf"] = str(rs).split()[0].lower()
    return out


def _bodies(msg):
    text, htmls, atts = [], [], []
    for part in msg.walk():
        if part.is_multipart():
            continue
        fn = part.get_filename()
        ctype = part.get_content_type()
        if fn or part.get_content_disposition() == "attachment":
            data = part.get_payload(decode=True) or b""
            atts.append((fn or "(unnamed)", ctype, data))
            continue
        try:
            payload = part.get_content()
        except Exception:  # noqa: BLE001
            payload = (part.get_payload(decode=True) or b"").decode("utf-8", "replace")
        if isinstance(payload, bytes):
            payload = payload.decode("utf-8", "replace")
        (htmls if ctype == "text/html" else text).append(payload)
    return "\n".join(text), "\n".join(htmls), atts


def _visible(h):
    h = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", h)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"(?s)<[^>]+>", " ", h))).strip()


def attachment_facts(fn, ctype, data):
    exts = [e.lower() for e in fn.split(".")[1:]]
    f = {"name": fn[:120], "type": ctype, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    flags = []
    if len(exts) >= 2 and exts[-1] in RISKY_EXT and exts[-2] in {"pdf", "doc", "docx", "xls", "xlsx",
                                                                  "jpg", "png", "txt", "invoice"}:
        flags.append(f"double extension (.{exts[-2]}.{exts[-1]})")
    if exts and exts[-1] in RISKY_EXT - ARCHIVES:
        flags.append(f".{exts[-1]} files can run code")
    if "‮" in fn:
        flags.append("right-to-left override character hides the real extension")
    magic = data[:8]
    if magic.startswith(b"MZ") and (not exts or exts[-1] not in {"exe", "dll", "scr"}):
        flags.append("is a Windows executable despite its name")
    if magic.startswith(b"PK") and exts and exts[-1] in {"pdf", "jpg", "png", "txt"}:
        flags.append("is a ZIP archive despite its name")
    f["flags"] = flags
    return f


def analyze_email(raw, ex=None, save_dir=None):
    if len(raw) < 300 and "\n" not in raw and Path(raw).is_file():
        raw = Path(raw).read_text(errors="replace")
    msg = email.message_from_string(raw, policy=email.policy.default)
    fname, faddr, fdom = _addr(msg.get("From"))
    res = {"from": {"display_name": fname[:80], "address": faddr, "domain": fdom},
           "subject": str(msg.get("Subject", ""))[:200]}
    flags = []
    # Reply-To / Return-Path / Sender on another domain is normal for mailing lists and bulk-mail
    # services, so it's reported as a fact, not a flag; the model weighs it with the rest.
    for h in ("Reply-To", "Return-Path", "Sender"):
        _, a, d = _addr(msg.get(h))
        if a:
            res[h.lower().replace("-", "_")] = a
            if d and fdom and registered_domain(d) != registered_domain(fdom):
                res.setdefault("other_domains", []).append(f"{h}: {d}")
    if fname:
        m = re.search(r"[\w.+-]+@([\w-]+\.[\w.-]+)", fname)
        if m and registered_domain(m.group(1).lower()) != registered_domain(fdom):
            flags.append(f"display name shows a different address ({m.group(0)})")
        for b in BRANDS:
            if re.search(rf"\b{b}\b", fname.lower().replace(" ", "")) and fdom and \
                    not any(registered_domain(fdom) == d for d in BRANDS[b]):
                flags.append(f"display name says '{b}' but the sender domain is {fdom}")
                break
    if fdom:
        fu = analyze_url(fdom)
        if fu.get("imitates") and fu["imitates"][0]["strength"] == "strong":
            flags.append(f"sender domain imitates {fu['imitates'][0]['brand']} "
                         f"({fu['imitates'][0]['how']})")
    auth = _auth_results(msg)
    if auth:
        res["authentication"] = auth
        for mech in ("spf", "dkim", "dmarc"):
            if auth.get(mech) and auth[mech] not in ("pass", "bestguesspass"):
                flags.append(f"{mech.upper()} {auth[mech]}")
        if auth.get("dkim_domain") and fdom and registered_domain(auth["dkim_domain"]) != registered_domain(fdom):
            flags.append(f"DKIM signed by {auth['dkim_domain']}, not the From domain")
    else:
        res["authentication"] = "no Authentication-Results header (can't confirm SPF/DKIM/DMARC)"
    mid = str(msg.get("Message-ID", ""))
    m = re.search(r"@([\w.-]+)>?", mid)
    if m and fdom and registered_domain(m.group(1).lower()) != registered_domain(fdom):
        res["message_id_domain"] = m.group(1).lower()
    hops = []
    for r in (msg.get_all("Received", []) or [])[::-1]:  # oldest first
        r = re.sub(r"\s+", " ", str(r))
        fm = re.search(r"from ([^\s;()]+)(?: \(([^)]*)\))?", r)
        ip = re.search(r"\[(\d{1,3}(?:\.\d{1,3}){3}|[0-9a-f:]{6,})\]", r, re.I)
        hops.append({"from": fm.group(1)[:80] if fm else None, "ip": ip.group(1) if ip else None})
    if hops:
        res["received_hops"] = len(hops)
        res["origin_hop"] = hops[0]
    text, htm, atts = _bodies(msg)
    links, mism = [], []
    for a_href, a_text in re.findall(r"(?is)<a\b[^>]*href\s*=\s*[\"']?([^\"'\s>]+)[^>]*>(.*?)</a>", htm):
        a_href = html.unescape(a_href)
        shown = _visible(a_text)
        if a_href.lower().startswith(("http", "www")):
            links.append(a_href)
            sm = re.search(r"(?:https?://)?((?:[\w-]+\.)+[a-z]{2,})", shown, re.I)
            hh = urllib.parse.urlsplit(a_href if "://" in a_href else "http://" + a_href).hostname or ""
            if sm and registered_domain(sm.group(1).lower()) != registered_domain(hh.lower()):
                mism.append({"shows": sm.group(1)[:80], "goes_to": hh[:80]})
        elif a_href.lower().startswith("mailto:"):
            continue
    links += URL_RE.findall(text) + URL_RE.findall(_visible(htm))
    uniq = list(dict.fromkeys(l.rstrip(".,;") for l in links))
    if mism:
        flags.append(f"{len(mism)} link(s) show one address but go to another")
        res["link_text_mismatch"] = mism[:5]
    res["links"] = [{k: v for k, v in analyze_url(l).items() if k in ("url", "registered_domain",
                     "imitates", "flags", "official_domain_of", "unicode_host")} for l in uniq[:MAX_URLS]]
    if len(uniq) > MAX_URLS:
        res["links_total"] = len(uniq)
    body = text.strip() or _visible(htm)
    if htm and re.search(r"(?is)<form\b.*?type\s*=\s*[\"']?password", htm):
        flags.append("the email itself contains a password form")
    res["body_excerpt"] = body[:1500]
    if atts:
        res["attachments"] = []
        for fn, ct, data in atts[:8]:
            f = attachment_facts(fn, ct, data)
            if save_dir is not None and ex is not None:
                safe = re.sub(r"[^\w.-]", "_", fn)[:80]
                dest = f"{save_dir}/{f['sha256'][:12]}_{safe}"
                ex.write_file(dest, data)
                f["saved_to"] = dest
            res["attachments"].append(f)
    res["flags"] = flags
    return res


# ---------------------------------------------------------------------------------------------
# Web pages

def analyze_page(src, page_url=None, fetch=None):
    """src: HTML text, a path to an .html file, or a URL (fetched once via `fetch`)."""
    if re.match(r"^(https?://|www\.)", src.strip(), re.I) and "\n" not in src.strip():
        page_url = src.strip()
        if fetch is None:
            return {"error": "fetching pages is disabled here; save the HTML and pass its path"}
        src = fetch(page_url)
    elif len(src) < 400 and "\n" not in src and Path(src).is_file():
        src = Path(src).read_text(errors="replace")
    h = src[:2_000_000]
    host = (urllib.parse.urlsplit(page_url).hostname or "").lower() if page_url else ""
    res = {"url": page_url, "host": host} if page_url else {}
    flags = []
    t = re.search(r"(?is)<title[^>]*>(.*?)</title>", h)
    res["title"] = _visible(t.group(1))[:150] if t else ""
    text = _visible(h)
    res["text_excerpt"] = text[:800]
    forms = []
    for fm in re.finditer(r"(?is)<form\b([^>]*)>(.*?)</form>", h):
        attrs, inner = fm.group(1), fm.group(2)
        act = re.search(r"action\s*=\s*[\"']?([^\"'\s>]*)", attrs, re.I)
        act = html.unescape(act.group(1)) if act else ""
        fields = []
        for inp in re.finditer(r"(?is)<input\b([^>]*)>", inner):
            ia = inp.group(1)
            typ = (re.search(r"type\s*=\s*[\"']?(\w+)", ia, re.I) or [None, "text"])[1].lower()
            nm = (re.search(r"name\s*=\s*[\"']?([\w\[\].-]+)", ia, re.I) or [None, ""])[1].lower()
            if typ in ("hidden", "submit", "button"):
                continue
            fields.append(typ if typ == "password" else (nm or typ))
        f = {"action": act[:150] or "(same page)", "fields": fields[:12]}
        ah = urllib.parse.urlsplit(act).hostname if act.startswith(("http", "//")) else None
        if ah and host and registered_domain(ah.lower()) != registered_domain(host):
            f["sends_to_other_site"] = ah.lower()
        forms.append(f)
    if forms:
        res["forms"] = forms[:5]
        if any("password" in f["fields"] for f in forms):
            flags.append("asks for a password")
        sens = {x for f in forms for x in f["fields"]} & {"card", "cardnumber", "cc", "cvv", "cvc", "ssn",
                                                          "pin", "otp", "code", "expiry", "seed", "phrase"}
        if sens:
            flags.append(f"asks for sensitive data ({', '.join(sorted(sens))})")
        if any("sends_to_other_site" in f for f in forms):
            flags.append("a form submits to a different site")
    low = h.lower()
    ex = [e for e in EXFIL if e in low]
    if ex:
        flags.append(f"sends data to {', '.join(ex)} (common in phishing kits)")
    scripts = re.findall(r"(?is)<script\b[^>]*>(.*?)</script>", h)
    obf = sorted({k for k in ("eval(", "atob(", "unescape(", "fromCharCode", "document.write(",
                              "window.location", "\\x") if any(k in s for s in scripts)})
    if obf:
        res["script_signals"] = obf
    if any(re.search(r"[A-Za-z0-9+/=]{400,}", s) for s in scripts):
        flags.append("long base64 blob in a script (hidden content)")
    if re.search(r"(?i)<meta[^>]+http-equiv\s*=\s*[\"']?refresh", h):
        flags.append("meta refresh redirect")
    if re.search(r"(?is)<iframe\b[^>]*(width\s*=\s*[\"']?0|display\s*:\s*none|visibility\s*:\s*hidden)", h):
        flags.append("hidden iframe")
    # Brand on the page vs where it's hosted.
    hay = (res["title"] + " " + text[:3000]).lower()
    seen = []
    for b in BRANDS:
        if len(b) >= 4 and re.search(rf"\b{b}\b", hay):
            seen.append(b)
    if seen:
        res["brands_mentioned"] = seen[:5]
        if host and not any(official(b, registered_domain(host)) for b in seen) and forms:
            flags.append(f"page looks like {seen[0]} but is hosted on {registered_domain(host)}")
    ext_links = [urllib.parse.urlsplit(l).hostname for l in re.findall(r"(?i)href\s*=\s*[\"'](https?://[^\"']+)", h)]
    ext_links = [registered_domain(x) for x in ext_links if x]
    if ext_links:
        top = max(set(ext_links), key=ext_links.count)
        res["most_linked_domain"] = f"{top} ({ext_links.count(top)} of {len(ext_links)} links)"
        if host and top != registered_domain(host) and ext_links.count(top) >= 5:
            flags.append(f"most links point to {top}, not to the site itself (copied page)")
    comments = [c.strip()[:100] for c in re.findall(r"(?s)<!--(.*?)-->", h) if c.strip()][:3]
    if comments:
        res["html_comments"] = comments
    if host:
        u = analyze_url(page_url)
        res["url_flags"] = u["flags"]
        if u.get("imitates"):
            res["url_imitates"] = u["imitates"]
    res["flags"] = flags
    return res


# ---------------------------------------------------------------------------------------------
# Files (static, through the executor so it works on the device and in the lab container)

def _run(ex, cmd, t=60):
    p = ex.run(cmd, t)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


def analyze_file(ex, path):
    q = shlex.quote(path)
    rc, out, _ = _run(ex, f"test -f {q} && stat -c %s {q} && sha256sum {q} | cut -c1-64 && file -b {q}")
    lines = out.strip().splitlines()
    if rc != 0 or len(lines) < 3:
        return {"error": f"no such file: {path}"}
    res = {"path": path, "size": int(lines[0]), "sha256": lines[1], "file_type": lines[2][:200]}
    name = Path(path).name
    res.update({k: v for k, v in attachment_facts(name, "", b"").items() if k == "flags"})
    flags = res["flags"]
    ft = lines[2].lower()
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext in ("pdf", "doc", "docx", "jpg", "png", "txt") and ("executable" in ft or "pe32" in ft):
        flags.append(f"named .{ext} but is a Windows executable")
    missing = []

    def have(tool):
        r, o, _ = _run(ex, f"command -v {tool}", 10)
        if r != 0:
            missing.append(tool)
        return r == 0

    if any(k in ft for k in ("composite document", "microsoft word", "microsoft excel", "microsoft powerpoint",
                             "microsoft ooxml", "opendocument")) or ext in ("doc", "docm", "xls", "xlsm",
                                                                            "ppt", "pptm", "docx", "xlsx"):
        if have("olevba"):
            _, o, _ = _run(ex, f"olevba --json {q} 2>/dev/null", 120)
            try:
                items = [x for x in json.loads(o) if x.get("type") in ("OLE", "OpenXML", "Text", "MHTML",
                                                                         "FlatOPC_XML", "Word2003_XML", "PPT")]
                an = [a for it in items for a in (it.get("analysis") or [])]
                macros = sum(len(it.get("macros") or []) for it in items)
                res["macros"] = macros
                if an:
                    res["macro_findings"] = [f"{a['type']}: {a['keyword']}" for a in an][:15]
                    if any(a["type"] == "AutoExec" for a in an):
                        flags.append("macro runs automatically when the document is opened")
                    if any(a["type"] == "Suspicious" for a in an):
                        flags.append("macro uses suspicious functions (see macro_findings)")
                    if any(a["type"] == "IOC" for a in an):
                        flags.append("macro contains URLs/IPs/file names (IOCs)")
            except (ValueError, KeyError, TypeError):
                res["macros"] = "olevba could not parse the file"
    if "pdf" in ft or ext == "pdf":
        if have("pdfid"):
            _, o, _ = _run(ex, f"pdfid {q} 2>/dev/null", 60)
            counts = {k: int(v) for k, v in re.findall(r"^\s*(/\w+)\s+(\d+)", o, re.M)}
            keys = ["/JS", "/JavaScript", "/OpenAction", "/AA", "/Launch", "/EmbeddedFile", "/URI",
                    "/AcroForm", "/XFA", "/ObjStm"]
            res["pdf_keywords"] = {k: counts.get(k, 0) for k in keys if counts.get(k, 0)}
            if counts.get("/JS") or counts.get("/JavaScript"):
                flags.append("PDF contains JavaScript")
            if counts.get("/OpenAction") or counts.get("/AA"):
                flags.append("PDF runs an action automatically when opened")
            if counts.get("/Launch"):
                flags.append("PDF can launch a program")
            if counts.get("/EmbeddedFile"):
                flags.append("PDF has an embedded file")
            _, o, _ = _run(ex, f"grep -ac '/URI' {q}", 30)
            if o.strip().isdigit() and int(o.strip()):
                res["pdf_keywords"]["/URI"] = int(o.strip())

    if any(k in ft for k in ("zip archive", "iso 9660", "7-zip", "rar archive", "gzip", "cabinet",
                             "udf filesystem")) and not ext.endswith(("docx", "xlsx", "pptx")):
        _, o, _ = _run(ex, f"7z l -ba -slt {q} 2>&1 | grep -E '^(Path|Encrypted) =' | head -80", 60)
        names = re.findall(r"^Path = (.+)$", o, re.M)
        res["archive_contents"] = names[:20]
        if re.search(r"^Encrypted = \+", o, re.M):
            flags.append("password-protected archive (hides contents from scanners)")
        risky = [n for n in names if n.rsplit(".", 1)[-1].lower() in RISKY_EXT - {"zip", "html", "htm"}]
        if risky:
            flags.append(f"archive contains risky files: {', '.join(risky[:5])}")
    if ext in ("html", "htm", "shtml", "svg", "hta", "xhtml") or "html" in ft or "svg" in ft:
        _, o, _ = _run(ex, f"head -c 2000000 {q}", 30)
        pg = analyze_page(o)
        for k in ("title", "forms", "script_signals", "brands_mentioned"):
            if pg.get(k):
                res[k] = pg[k]
        flags += pg["flags"]
        if re.search(r"(?i)<script|window\.location|on(load|error)\s*=", o):
            flags.append("contains script that runs when opened in a browser")
        if any(f.get("action", "").startswith("http") for f in pg.get("forms", [])):
            flags.append("a form sends what you type to " + ", ".join(sorted({
                urllib.parse.urlsplit(f["action"]).hostname or "?" for f in pg["forms"]
                if f.get("action", "").startswith("http")})))
    if "ms windows shortcut" in ft or ext == "lnk":
        if have("lnkinfo"):
            _, o, _ = _run(ex, f"lnkinfo {q} 2>/dev/null", 30)
            tgt = re.findall(r"(?:Local path|Relative path|Command line arguments|Working directory)\s*:\s*(.+)", o)
            res["shortcut"] = [t.strip()[:200] for t in tgt][:6]
            if re.search(r"powershell|cmd(\.exe)?|mshta|wscript|cscript|rundll32|regsvr32|curl|bitsadmin",
                         o, re.I):
                flags.append("shortcut launches a command interpreter / downloader")
    if have("exiftool"):
        _, o, _ = _run(ex, f"exiftool -j -FileType -MIMEType -Author -Creator -Producer -CreateDate "
                           f"-LastModifiedBy -Company -Title {q} 2>/dev/null", 60)
        try:
            meta = {k: v for k, v in json.loads(o)[0].items() if k != "SourceFile" and v}
            res["metadata"] = meta
            real = str(meta.get("FileType", "")).lower()
            if real and ext in DOC_EXT and not real.startswith(DOC_EXT[ext][:3]):
                flags.append(f"named .{ext} but the content is {meta['FileType']}")
        except (ValueError, IndexError):
            pass
    _, o, _ = _run(ex, f"strings -n 6 {q} | grep -Eio '(https?://[^ \"<>]{{4,120}})|(powershell[^\"]{{0,80}})' "
                       f"| sort -u | head -15", 60)
    if o.strip():
        res["strings_of_interest"] = o.strip().splitlines()[:15]
    if missing:
        res["tools_missing"] = sorted(set(missing))
    res["flags"] = flags
    return res


# ---------------------------------------------------------------------------------------------

def inspect(ex, kind, target, fetch=None):
    kind = (kind or "").lower()
    if kind == "url":
        return {"kind": "url", **analyze_url(target)}
    if kind == "email":
        return {"kind": "email", **analyze_email(target, ex, OUT_DIR + "/attachments")}
    if kind == "page":
        return {"kind": "page", **analyze_page(target, fetch=fetch)}
    if kind == "file":
        return {"kind": "file", **analyze_file(ex, target)}
    return {"error": f"unknown kind '{kind}' (use email, url, page or file)"}


if __name__ == "__main__":
    import sys
    import subprocess
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import shell_tools
    print(json.dumps(inspect(shell_tools.LocalExec(), sys.argv[1], sys.argv[2]), indent=1, ensure_ascii=False))
