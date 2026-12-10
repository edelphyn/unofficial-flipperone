# Delphyn v0.2: datasets and document sources

Draft, 2026-12-09. Nothing here has been downloaded for v0.2 yet. Each license is re-checked at download time
and recorded in the pack/dataset metadata.

## 1. Legend

**Open?**
- **Open**: free to use and redistribute (public domain, CC0, CC BY, CC BY-SA, MIT/Apache/BSD, GPL/GFDL with
  their conditions).
- **Free, restricted**: no charge, but with limits (non-commercial, research-only, no redistribution, no
  derivatives, or a site's terms).
- **Not open**: copyrighted or paid; not used.

**Use**: `T` = training data · `R` = RAG knowledge pack (published) · `E` = evaluation only ·
`DB` = on-device security database (published).

**Public-only rule (user, 2026-12-09):** the RAG and the security DB are published as a public Hugging Face
dataset, so a source goes into them only if its license allows public redistribution. Anything unlicensed,
"all rights reserved", restricted or unclear stays out until its license is verified or its owner gives
permission. Every license is verified at download time, and the result is recorded per source in the dataset
card.

**Status**: `ok` = license known and fits the use · `verify` = likely fine, license to be confirmed at
download · `ask` = needs permission or a user decision · `excluded` = not used (reason given).

## 2. Our own and generated data

| Source | Use | Open? | Status | Notes |
|---|---|---|---|---|
| Teacher-generated examples (gpt-oss-120b, Apache-2.0; per task the teacher the comparison picks) | T | Open (ours) | in progress | answers, teach explanations, RAG-grounded Q&A, code, log analysis; checked by a model of another family; no Claude outputs, no Chinese-model outputs |
| Teacher questions (~5,900, gpt-oss-120b, from pack passages) | T, E | Open (ours) | ok (2026-12-09) | split train / held-out by passage; checked by Laguna S 2.1 (5,846 kept); 5 near-duplicates dropped |
| Grounded RAG answers (gpt-oss-120b medium; do, teach, "not covered") | T | Open (ours) | in progress (2026-12-10) | 4,840 from the checked train questions; automatic checks, then Laguna S 2.1 checks every command, option and number against the passages |
| Realistic search queries (gpt-oss-120b) | T, E | Open (ours) | ok (2026-12-10) | how users really type; ~970 held-out (retrieval test), ~2,600 train (embedder fine-tune) |
| Lab-generated logs and outputs (our containers) | T, E | Open (ours) | ok | real services and scripted scenarios, known ground truth |
| Lab command outputs (169 Linux and security commands, isolated lab network with no internet) | T | Open (ours) | ok (2026-12-10) | Debian 13 containers; scans only of lab hosts; host details scrubbed |
| Execution-checked code tasks (ours) | T, E | Open (ours) | ok | compiled and tested in the lab |
| v0.1 non-tool examples (answers, clarify, teach variants) | T | Open (ours) | verify | only after removing tool calls, `escalate`, and the ~12 third-party-probing examples |
| v0.1 knowledge base build (our parsed sources) | R | as each source | ok | starting corpus; each source below |

## 3. General Linux, Debian and Flipper

| Source | Use | License | Open? | Status |
|---|---|---|---|---|
| Debian 13 man pages (sections 1, 2, 3, 5, 7, 8) | R, T | per page (GPL, BSD, MIT, man-pages licenses) | Open | ok |
| Debian 13 man pages: network and security tools (tcpdump, ncat, gpg, ufw, fail2ban, WireGuard, Lynis, ClamAV, AIDE, auditd, AppArmor...; 106 pages, 29 packages, Debian main only) | R, T | per page (GPL, BSD, MIT) | Open | ok (2026-12-09) |
| Linux man-pages project | R | various permissive "verbatim" licenses | Open | ok |
| tldr-pages | R, T | CC BY 4.0 | Open | ok |
| systemd docs and man pages | R | LGPL-2.1+ | Open | ok |
| NetworkManager, wpa_supplicant, iproute2, iw docs | R | GPL/LGPL/BSD | Open | ok |
| Debian Reference; Debian Administrator's Handbook | R | GPL-2+; CC BY-SA 3.0 / GPL-2+ | Open | ok |
| Arch Wiki (selected pages) | R | GFDL 1.3+ | Open | ok (distro differences noted) |
| Bash manual, GNU coreutils/findutils manuals | R | GFDL | Open | ok |
| Flipper Zero firmware docs and CLI (flipperzero-firmware repo) | R, T | GPL-3.0 | Open | ok |
| Flipper One MCU firmware (github.com/flipperdevices/flipperone-mcu-firmware: code and docs/) | R, T | MIT, some files GPL-3.0-or-later (LICENSE.md, checked 2026-12-09) | Open | ok |
| Flipper Zero user docs (docs.flipper.net/zero) | — | none; site footer: content "owned or licensed by Flipper Devices" | Not open | excluded from RAG (ask Flipper Devices) |
| Flipper One docs (github.com/flipperdevices/flipperone-docs → docs.flipper.net/one), FlipCTL docs, dev logs | — | no license in the repo (checked via GitHub API 2026-12-09); same footer | Not open | excluded from RAG (ask Flipper Devices) |
| FlipCTL repository (github.com/flipperdevices/flipctl) | — | no license file (checked 2026-12-09) | Not open | excluded from RAG (ask) |
| Stack Exchange dumps (unix, superuser, serverfault, networkengineering, ham, electronics, security, raspberrypi, robotics) | T, R | CC BY-SA 4.0, plus Stack Exchange's dump terms (login required since 2024; terms on AI training) | Free, restricted | verify |
| Wikipedia (computing, networking, radio articles) | R, T | CC BY-SA 4.0 | Open | ok |

## 4. Coding

| Source | Use | License | Open? | Status |
|---|---|---|---|---|
| glibc manual | R | GFDL 1.3 | Open | ok |
| cppreference (C pages) | R | CC BY-SA 3.0 and GFDL | Open | ok |
| Linux kernel documentation (driver API, device tree, GPIO/I²C/SPI) | R | GPL-2.0 (mostly) | Open | ok |
| The Rust Book, Rust by Example, Cargo book, Rustonomicon, std docs | R, T | MIT / Apache-2.0 | Open | ok |
| Crate docs: tokio, serde, clap, nix, embedded-hal, linux-embedded-hal, gpio-cdev, i2cdev | R | per crate (MIT / Apache-2.0) | Open | ok |
| Slint docs | R | MIT (Slint repo states docs and examples are MIT) | Open | ok (secondary topic; CODING.md §1) |
| MDN Web Docs (HTML, CSS, JS subset) | R | prose CC BY-SA 2.5; code samples CC0 | Open | ok |
| React docs (react.dev) | R | CC BY 4.0 | Open | verify |
| Node.js docs | R | MIT | Open | ok |
| Ink (React for CLIs) docs | R | MIT | Open | ok |
| Python docs (stdlib) | R | PSF license (examples 0BSD) | Open | ok |
| Go docs and Effective Go | R | CC BY 4.0 (code BSD-3) | Open | ok |
| llama.cpp and ggml (docs, server API, GGUF spec) | R, T | MIT | Open | ok |
| Exercism tracks (C, Rust, Go, JS, Python, Bash) | T, E | MIT | Open | ok |
| Rosetta Code | T | GFDL 1.2 | Open | ok (copyleft; attribution kept) |
| The Stack v2 (permissive-licensed C, Rust, JS/TS, Go, Python, Shell files) | T (seeds) | per file (MIT/Apache/BSD only); BigCode terms of use | Open (with terms) | verify |
| CommitPackFT | T | MIT (dataset); per-repo permissive | Open | ok |
| BigCode self-oss-instruct-sc2-exec-filter-50k | T | ODC-By (StarCoder2-generated, Python) | Open | ok (small share) |
| ROS 2 documentation | R | CC BY 4.0 | Open | verify |
| colcon, rclcpp/rclpy API docs | R | Apache-2.0 | Open | ok |
| GNU Radio docs, SoapySDR, librtlsdr docs | R | GPL-3.0 / BSL-1.0 / GPL-2.0 | Open | verify (wiki pages) |

## 5. Security: phishing, spam, malware

| Source | Use | License | Open? | Status |
|---|---|---|---|---|
| MalwareBazaar (abuse.ch) hashes and metadata | DB, T | CC0 (free Auth-Key needed) | Open | ok |
| URLhaus (abuse.ch) | DB, T | CC0 (free Auth-Key) | Open | ok |
| ThreatFox (abuse.ch) IOCs | DB, T | CC0 (free Auth-Key) | Open | ok |
| NIST NSRL RDS (known-good hashes) | DB (optional subset) | public domain (US gov) | Open | ok |
| PhishTank | — | free, "restrictive license" per its terms | Free, restricted | excluded (not publicly redistributable) |
| MITRE ATT&CK (techniques, software, groups) | R, T | ATT&CK Terms of Use (royalty-free, attribution) | Open | ok |
| CISA Known Exploited Vulnerabilities catalog | R | CC0 | Open | ok |
| Wikipedia: Simplified Technical English (rev. 1389258115) | R | CC BY-SA 4.0 | Open | ok (2026-12-09) |
| Delphyn writing guide (`docs/v0.2/STYLE.md`) | R | Apache-2.0 (own) | Open | ok (2026-12-09) |
| ASD-STE100 standard and dictionary | — | © ASD, all rights reserved (free download only) | not redistributable | excluded from the public RAG (permission needed) |
| NVD / CVE records | R | public domain (NVD) / CVE Terms of Use | Open | ok |
| Sigma rules (SigmaHQ) | R, T | Detection Rule License 1.1 | Open | ok |
| OWASP Cheat Sheet Series | R | CC BY-SA 4.0 | Open | ok |
| GTFOBins | R | GPL-3.0 | Open | ok |
| YARA-Forge rule packages | R | mixed per-rule licenses | mixed | verify per rule; only rules whose license allows redistribution |
| SMS Spam Collection (UCI) | T | CC BY 4.0 | Open | ok |
| PhiUSIIL Phishing URL dataset (UCI) | T | CC BY 4.0 | Open | ok |
| Phishing Websites dataset (UCI) | T | CC BY 4.0 | Open | ok |
| phishing_pot | E | (eval-only by user rule) | n/a | eval-only |
| SpamAssassin public corpus | E | (eval-only by user rule) | n/a | eval-only |
| Enron email corpus | E | (eval-only by user rule) | n/a | eval-only |
| Private phishing set | E | private; stays on its machine | n/a | eval-only |
| ClamAV signature databases | — | redistribution terms not confirmed | unclear | excluded for now (abuse.ch covers hashes) |
| OpenPhish community feed | — | proprietary | Not open | excluded |

## 6. Radio, ham, CB and emergency communications

| Source | Use | License | Open? | Status |
|---|---|---|---|---|
| NCVEC question pools (Technician, General, Extra) | R, T, E | public domain | Open | ok (in v0.1) |
| 47 CFR Part 97 (amateur) | R, T | public domain (eCFR) | Open | ok (in v0.1) |
| 47 CFR Part 95 (CB, FRS, GMRS, MURS) | R, T | public domain (eCFR) | Open | ok |
| 47 CFR Part 15 (unlicensed devices) and Part 90 extracts | R | public domain (eCFR) | Open | ok |
| NTIA US frequency allocation chart and tables | R | public domain (US gov) | Open | ok |
| NIFOG (CISA National Interoperability Field Operations Guide) | R | US gov publication, free | Open (likely public domain) | verify |
| FEMA ICS/NIMS references (ICS forms, comms unit guides) | R | public domain (US gov) | Open | ok |
| NWS SKYWARN spotter guides; NOAA Weather Radio station list | R | public domain (US gov) | Open | ok |
| USCG marine VHF channel information | R | public domain (US gov) | Open | ok |
| US Army TM 11-666 (antennas and radio propagation); FM 24-18 (field radio techniques, expedient antennas) | R, T | US gov; public-release status to confirm per document | Open (likely) | verify |
| NTIA/ITS propagation publications | R | public domain (US gov) | Open | ok |
| APRS Protocol Reference 1.0.1 and the APRS 1.1/1.2 addenda | R, T | freely distributed by the APRS working group/TAPR; terms not formal | Free | verify |
| AX.25 2.2 specification (TAPR) | R | free download; terms to confirm | Free | verify |
| Meshtastic docs | R | to confirm | Free | verify |
| Winlink / VARA / JS8Call / WSJT-X docs | R | GPL-3.0 (WSJT-X, JS8Call); others to confirm | mixed | verify |
| IARU region band plans | — | free PDFs; IARU copyright | Not open | excluded unless a license is found (band edges come from 47 CFR 97 and the NTIA chart instead) |
| Wikipedia radio articles (antennas, modes, propagation, APRS, CB, SDR) | R, T | CC BY-SA 4.0 | Open | ok |
| ham.stackexchange | T, R | CC BY-SA 4.0 (+ dump terms) | Free, restricted | verify (with §3) |
| **RepeaterBook** listings | — | ToU forbid offline bundling, mirroring and model training without written permission | Not open | excluded |
| **HearHam** repeater list (JSON API) | — | site says "free to use, and free to use in your application"; no formal license | unclear | excluded unless the owner grants a redistribution license |
| **NetFinder** (ham net directory) | — | community-edited; no license found | unclear | excluded |
| ARRL Net Directory | — | ARRL copyright | Not open | excluded |
| ARRL Handbook, Antenna Book, ARES manual | — | ARRL copyright | Not open | excluded |
| RadioReference database | — | paid API, no redistribution | Not open | excluded |
| FCC ULS amateur license database | — | public domain, but names and home addresses | Open | excluded (personal data); call-sign format rules come from Part 97 instead |
| CelesTrak satellite elements; AMSAT satellite status | R (optional) | to confirm | Free | verify |
| ITU-R Recommendations / Radio Regulations | — | ITU copyright | Not open | excluded |
| LoRaWAN specifications (LoRa Alliance) | — | restricted | Not open | excluded (Meshtastic and Semtech app notes instead, if allowed) |

## 7. Logs and radio data

| Source | Use | License | Open? | Status |
|---|---|---|---|---|
| Lab scenarios (journald, auth, nginx, dnsmasq, hostapd, nftables, Zeek, Suricata, tcpdump text) | T, E | ours | Open | ok |
| Splunk attack_data | T | Apache-2.0 | Open | ok |
| OTRF Security-Datasets (Mordor) | T | MIT | Open | ok (mostly Windows; small share) |
| Zeek and Suricata docs (log formats, EVE JSON) | R | BSD / GPL-2.0 | Open | ok |
| rtl_433 (decoders, docs, device list) | R, T | GPL-2.0 | Open | ok |
| rtl_433_tests signal samples | T | to confirm | Free | verify |
| dump1090 / readsb format docs; gpsd AIS (AIVDM) docs | R | GPL / BSD | Open | ok |
| multimon-ng (POCSAG/FLEX/APRS decoding) | T (decoder) | GPL-2.0 | Open | ok |
| sigrok protocol decoders and docs | R, T | GPL-3.0 | Open | ok |
| can-utils | T (tool) | GPL-2.0 / BSD | Open | ok |
| Flipper Zero file formats (`.sub`, `.nfc`, `.ir`, `.rfid`), from the firmware docs | R, T | GPL-3.0 | Open | ok |
| LANL cyber-security datasets | T (optional) | free with citation; terms to confirm (single downloads only, no crawling) | Free | verify |
| OpenSky Network ADS-B data | — | non-commercial research terms | Free, restricted | excluded (we generate ADS-B text from known inputs instead) |
| Loghub (LogPAI, CUHK) | — | research/academic only; Chinese institution | Free, restricted | excluded |

## 8. Networking

| Source | Use | License | Open? | Status |
|---|---|---|---|---|
| IETF RFCs (TCP/IP, DNS, DHCP, HTTP, TLS, SSH, NTP, mDNS, IPv6 subset) | R | IETF Trust: may be copied in full; code BSD | Open | ok |
| Wireshark User's Guide and display-filter reference | R | GPL-2.0 | Open | ok |
| tcpdump and libpcap man pages | R | BSD | Open | ok |
| Nmap Reference Guide | R | Creative Commons (per nmap.org legal notice) | Open | verify |
| Scapy docs | R | GPL-2.0 | Open | ok |
| nftables wiki and man pages | R | GPL-2.0 / GFDL | Open | ok |

## 9. Models used to build the data (not datasets, listed for completeness)

| Model | Role | License | Notes |
|---|---|---|---|
| gpt-oss-120b (OpenAI) | teacher (questions, realistic queries, RAG answers so far) | Apache-2.0 | Spark (and the Tiiny box on the Mac) |
| Laguna S 2.1 (Poolside) | checker / judge | OpenMDW | Z13 and Spark |
| The 9 teacher candidates (`TEACHER_COMPARISON.md`) | per-task teacher and judges | per model | final pick after the comparison |
| EmbeddingGemma 300M fine-tuned (ours, from google/embeddinggemma-300m) | RAG search (ships with the packs) | Gemma terms | fine-tuned on the train split's teacher questions + realistic queries (2026-12-10) |
| EmbeddingGemma 300M (stock) | deduplication | Gemma terms | replaces v0.1's BAAI bge |

## 10. Excluded on principle

- Anything generated by Claude (user rule).
- Chinese models and data they generated (user rule): e.g., Qwen/DeepSeek-generated instruction sets,
  Nemotron post-training sets built with them, smol-smoltalk's Qwen subsets, OpenCoder, WizardLM/Evol-Instruct,
  BAAI bge, Alibaba GTE, Loghub.
- Raw Flipper Zero transcripts (user rule: not in training, backups or publishing).
- The eval-only sets (§5) in any training mix.
- Paid or no-redistribution sources (ARRL publications, RadioReference, ITU, LoRa Alliance, IEEE 802.11).
- v0.1 tool-calling trajectories and `escalate` data (no tools in v0.2).
