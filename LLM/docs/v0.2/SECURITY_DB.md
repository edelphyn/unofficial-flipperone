# Delphyn v0.2: phishing, spam and malware identification

Draft, 2026-12-09.

## 1. What the model does

Given an email (pasted text, headers or a saved `.eml`), an SMS, a URL, a file hash, or a description of a file
or message, the model gives:

1. a verdict: **phishing**, **spam**, **malware**, **scam/fraud**, **suspicious (unclear)** or **likely
   legitimate**;
2. how sure it is, and the specific evidence (each point quoted from the input or from a lookup);
3. what to do (don't click, report, verify through another channel, how to check further).

It never says "safe": the best verdict is "likely legitimate, no warning signs found". A hash or URL that
isn't in the database is "unknown", not clean.

## 2. Evidence the model is trained to use

- **Headers**: SPF/DKIM/DMARC results (`Authentication-Results`), `Received` chain, `Return-Path` vs `From`,
  `Reply-To` mismatches, display-name spoofing, sending infrastructure that doesn't fit the claimed sender.
- **Links**: lookalike and punycode domains, mismatched link text vs target, URL shorteners, raw IPs,
  newly-seen domains, credential-harvesting paths, attachments disguised by double extensions.
- **Content**: urgency and threats, payment or gift-card requests, credential or MFA-code requests, invoice
  and delivery lures, too-good-to-be-true offers, generic greetings.
- **Spam vs phishing**: unwanted bulk marketing is spam; impersonation to steal credentials or money is
  phishing; a malicious attachment or download is malware.
- **Lookups** (§3), placed in the prompt by the runtime (no tool call).

## 3. The on-device security database

One SQLite file built from free, redistributable feeds (licenses in `DATASETS.md` §5):

| Table | Source | Key | Fields kept |
|---|---|---|---|
| `malware_hash` | MalwareBazaar (abuse.ch, CC0) | sha256 (+ md5, sha1) | malware family/signature, file type, first seen, tags |
| `malicious_url` | URLhaus (abuse.ch, CC0) | URL and host | threat type, status, first seen, tags |
| `ioc` | ThreatFox (abuse.ch, CC0) | domain / IP:port / URL / hash | malware family, IOC type, confidence, first seen |
| `known_good` (optional) | NIST NSRL RDS (US gov, public domain) | sha256 | product name (reduces false alarms on system files) |
| `phish_url` (if allowed) | PhishTank (free; license to verify) | URL | verified flag, target brand |

How it is used: the runtime extracts hashes, URLs, domains and IPs from the message (and computes the
sha256 of a file the user points to), looks them up, and adds the result to the `<reference>` block:

```
[1] Security DB · sha256 9f2c…e1 · MalwareBazaar (2026-12-08)
match: family AgentTesla; file type exe; first seen 2026-11-30; tags: stealer
[2] Security DB · host login-micr0soft-verify.example · URLhaus (2026-12-08)
no match (database is 1 day old; unknown ≠ safe)
```

Size: MalwareBazaar has well over a million samples; storing only sha256 (32 bytes as binary) plus a family
id is about 60-100 MB. A compact tier stores the last 2 years of hashes or a Bloom filter (a few MB, with
"possible match, confirm online" semantics). NSRL is large (tens of GB unfiltered), so only an optional
ARM/Linux-relevant subset would be used.

## 4. Updates

abuse.ch publishes full dumps hourly and recent additions every few minutes. Access needs a free Auth-Key
(from auth.abuse.ch, since 2025). The release ships a dated snapshot plus an updater for the device (daily
diff; respect abuse.ch's fetch limits: full dumps at most hourly). The prompt always shows the DB date.

## 5. Training data

Training uses only data allowed for training (`DATASETS.md` §5):

- generated phishing, spam, scam and legitimate emails/SMS (teacher gpt-oss-120b, varied brands, languages and
  lures), with realistic headers built in the lab mail server so SPF/DKIM/DMARC results are real;
- SMS Spam Collection and phishing-URL datasets marked open in `DATASETS.md`;
- lookup-grounded examples built from the security DB (hash hits, misses, URL hits);
- explanations of malware families from MITRE ATT&CK software entries.

**Eval-only, never trained on** (user rule): phishing_pot, the SpamAssassin public corpus, Enron, and the
private phishing set (which stays on its machine).

## 6. Testing

- Verdict accuracy and false-alarm rate on the eval-only sets (phishing_pot, SpamAssassin, Enron, private set).
- Evidence quality: every listed reason must be present in the input or lookup (judged by a second model).
- Lookup behavior: hits reported correctly; misses never reported as clean.
