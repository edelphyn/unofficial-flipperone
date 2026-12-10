"""Delphyn v0.2: every source of the public knowledge packs (docs/v0.2/DATASETS.md).

The RAG is published as a public dataset (user, 2026-12-09), so a source is used only if its license allows
public redistribution. Each source names the license expected and how fetch_sources.py proves it from the
downloaded copy itself (a license file, a notice in the text, or US-government authorship). A source whose
proof isn't found is recorded as excluded, never packed.

fetch:  git  shallow clone; `paths` makes it sparse (repo root files always come along: LICENSE, README)
        url  single files (`url` is a list); no crawling
        man  man pages rendered in the Debian 13 lab container (flab-deb)
check:  ("debmain",)             man pages: every page's package is in Debian main and ships a copyright file
        ("file", glob, regex)   a file of the download matches regex (case-insensitive)
        ("text", regex)         the downloaded text itself carries the notice
        ("usgov", why)          a work of the US government (17 U.S.C. 105): public domain
"""

S = []


def src(id, pack, title, fetch, url, license, check, attribution="", paths=None, exts=None, note=""):
    S.append(dict(id=id, pack=pack, title=title, fetch=fetch, url=url, license=license, check=check,
                  attribution=attribution, paths=paths, exts=exts, note=note))


GH = "https://github.com/"
MD = {".md", ".rst", ".txt", ".adoc"}

# --- writing style (user, 2026-12-09: technical answers in Simplified Technical English) ----------------------
# The ASD-STE100 standard itself is "all rights reserved" (free to download, not to republish), so the packs carry
# a CC BY-SA description of it and our own guide instead.
WP_STE = "https://en.wikipedia.org/w/index.php?title=Simplified_Technical_English&oldid=1389258115"
src("wikipedia-ste", "core", "Wikipedia: Simplified Technical English (revision 1389258115, 2026-12-02)", "url",
    [WP_STE], "CC-BY-SA-4.0", ("text", r"Creative Commons Attribution-ShareAlike 4\.0"),
    "Wikipedia contributors, \"Simplified Technical English\", CC BY-SA 4.0")
src("delphyn-style", "core", "Delphyn writing guide (technical and conversational style)", "local",
    "docs/v0.2/STYLE.md", "Apache-2.0", ("text", r"License: Apache-2\.0"), "Delphyn project, Apache-2.0")
# --- core: Linux, Debian, Flipper ---------------------------------------------------------------------------
src("man-debian", "core", "Debian 13 man pages (sections 1, 5, 7, 8)", "man", "debian:trixie (flab-deb)",
    "per package (GPL, BSD, MIT, man-pages licenses); Debian main only (DFSG-free)", ("debmain",),
    "the authors of each package (license: /usr/share/doc/<package>/copyright, recorded per page)",
    note="pages only from packages in Debian main (the image also enables contrib/non-free: those are skipped)")
# user 2026-12-09: the models must know basic Linux and security commands (nmap etc.). Tools the lab image lacks
# (tcpdump, ncat, gpg, dig, mtr, ufw, fail2ban, WireGuard, Lynis, ClamAV, AIDE, auditd...) come from a fresh
# debian:trixie container (flab-mansec, the lab image's keyring is outdated); pages already in man-debian are skipped.
src("man-debian-sec", "core", "Debian 13 man pages: network and security tools", "man",
    "debian:trixie (fresh image, network and security tools)",
    "per package (GPL, BSD, MIT, man-pages licenses); Debian main only (DFSG-free)", ("debmain",),
    "the authors of each package (license: /usr/share/doc/<package>/copyright, recorded per page)",
    note="only pages not already in man-debian; Debian main only (nikto is non-free and is not included)")
src("tldr", "core", "tldr-pages", "git", GH + "tldr-pages/tldr", "CC-BY-4.0",
    ("file", "LICENSE.md", r"Creative Commons Attribution 4\.0"),
    "tldr-pages contributors, CC BY 4.0", paths=["pages/common", "pages/linux"], exts={".md"})
src("flipperzero-fw", "core", "Flipper Zero firmware documentation", "git", GH + "flipperdevices/flipperzero-firmware",
    "GPL-3.0", ("file", "LICENSE", r"GNU GENERAL PUBLIC LICENSE\s+Version 3"),
    "Flipper Devices Inc., GPL-3.0", paths=["documentation"], exts=MD)
src("flipperone-mcu", "core", "Flipper One MCU firmware (docs and READMEs)", "git",
    GH + "flipperdevices/flipperone-mcu-firmware", "MIT (some files GPL-3.0-or-later)",
    ("file", "LICENSE.md", r"licensed under MIT"), "Flipper Devices Inc., MIT / GPL-3.0-or-later",
    paths=["docs", "applications", "lib"], exts=MD)
src("debian-reference", "core", "Debian Reference", "git", "https://salsa.debian.org/debian/debian-reference.git",
    "GPL-2.0-or-later", ("file", "*copyright*", r"GNU General Public License"), "Osamu Aoki, GPL-2+",
    paths=["rawxml", "debian"], exts={".rawxml"})
src("debian-handbook", "core", "The Debian Administrator's Handbook", "git",
    "https://salsa.debian.org/hertzog/debian-handbook.git", "CC-BY-SA-3.0 or GPL-2.0-or-later",
    ("file", "en-US/Book_Info.xml", r"Creative\s+Commons\s+Attribution-ShareAlike\s+3\.0"),
    "Raphaël Hertzog and Roland Mas, CC BY-SA 3.0 / GPL-2+", paths=["en-US"], exts={".xml"})
src("gnu-manuals", "core", "GNU Bash, coreutils, findutils and sed manuals", "url",
    ["https://www.gnu.org/software/bash/manual/bash.txt",
     "https://www.gnu.org/software/coreutils/manual/coreutils.txt",
     "https://www.gnu.org/software/findutils/manual/find.txt",
     "https://www.gnu.org/software/sed/manual/sed.txt"],
    "GFDL-1.3-or-later", ("text", r"GNU Free Documentation License"), "Free Software Foundation, GFDL")

# --- code ---------------------------------------------------------------------------------------------------
src("glibc-manual", "code", "The GNU C Library manual", "url",
    ["https://sourceware.org/glibc/manual/latest/text/libc.txt.gz"],
    "GFDL-1.3-or-later", ("text", r"GNU Free Documentation License"), "Free Software Foundation, GFDL")
src("linux-kernel-docs", "code", "Linux kernel documentation (driver API, device tree, GPIO/I2C/SPI, networking)",
    "git", GH + "torvalds/linux", "GPL-2.0", ("file", "COPYING", r"GNU General Public License"),
    "The Linux kernel developers, GPL-2.0",
    paths=["Documentation/driver-api", "Documentation/devicetree/usage-model.rst", "Documentation/i2c",
           "Documentation/spi", "Documentation/networking", "Documentation/admin-guide", "Documentation/userspace-api"],
    exts={".rst", ".txt"})
src("rust-book", "code", "The Rust Programming Language", "git", GH + "rust-lang/book", "MIT OR Apache-2.0",
    ("file", "LICENSE-MIT", r"Permission is hereby granted"), "The Rust Project, MIT/Apache-2.0", paths=["src"], exts={".md"})
src("rust-by-example", "code", "Rust by Example", "git", GH + "rust-lang/rust-by-example", "MIT OR Apache-2.0",
    ("file", "LICENSE-MIT", r"Permission is hereby granted"), "The Rust Project, MIT/Apache-2.0", paths=["src"], exts={".md"})
src("cargo-book", "code", "The Cargo Book", "git", GH + "rust-lang/cargo", "MIT OR Apache-2.0",
    ("file", "LICENSE-MIT", r"Permission is hereby granted"), "The Rust Project, MIT/Apache-2.0",
    paths=["doc/book/src"], exts={".md"})
src("nomicon", "code", "The Rustonomicon", "git", GH + "rust-lang/nomicon", "MIT OR Apache-2.0",
    ("file", "LICENSE-MIT", r"Permission is hereby granted"), "The Rust Project, MIT/Apache-2.0", paths=["src"], exts={".md"})
src("slint-docs", "code", "Slint documentation", "git", GH + "slint-ui/slint", "MIT (documentation)",
    ("file", "LICENSE.md", r"(?s)(docs|documentation).{0,200}MIT|MIT.{0,200}(docs|documentation)"),
    "SixtyFPS GmbH, MIT", paths=["docs"], exts={".md", ".mdx"},
    note="the Slint code is GPL/royalty-free/commercial; only the docs, if LICENSE.md says they are MIT")
src("mdn", "code", "MDN Web Docs (HTML, CSS, JavaScript)", "git", GH + "mdn/content", "CC-BY-SA-2.5 (prose), CC0 (code)",
    ("file", "LICENSE.md", r"CC-BY-SA v2\.5|Creative Commons Attribution-ShareAlike"), "Mozilla Contributors, CC BY-SA 2.5",
    paths=["files/en-us/web/html", "files/en-us/web/css", "files/en-us/web/javascript", "files/en-us/web/api/fetch_api"],
    exts={".md"})
src("react-docs", "code", "React documentation (react.dev)", "git", GH + "reactjs/react.dev", "CC-BY-4.0",
    ("file", "LICENSE-DOCS.md", r"Attribution 4\.0 International"), "Meta Platforms, Inc. and affiliates, CC BY 4.0",
    paths=["src/content/learn", "src/content/reference"], exts={".md"})
src("node-docs", "code", "Node.js API documentation", "git", GH + "nodejs/node", "MIT",
    ("file", "LICENSE", r"Permission is hereby granted"), "Node.js contributors, MIT", paths=["doc/api"], exts={".md"})
src("ink", "code", "Ink (React for command-line apps)", "git", GH + "vadimdemedes/ink", "MIT",
    ("file", "license", r"Permission is hereby granted"), "Vadim Demedes, MIT", paths=["docs"], exts={".md"})
src("python-docs", "code", "Python 3 documentation", "git", GH + "python/cpython", "PSF-2.0 (docs), 0BSD (examples)",
    ("file", "Doc/license.rst", r"PYTHON SOFTWARE FOUNDATION LICENSE"), "Python Software Foundation, PSF License",
    paths=["Doc/library", "Doc/tutorial", "Doc/reference", "Doc/howto", "Doc/license.rst"], exts={".rst"})
src("go-docs", "code", "Go documentation (spec, Effective Go, FAQ)", "git", "https://go.googlesource.com/website",
    "BSD-3-Clause", ("file", "LICENSE", r"Redistribution and use in source and binary forms"),
    "The Go Authors, BSD-3-Clause", paths=["_content/doc"], exts={".md", ".html"},
    note="the repository's LICENSE covers its content; its only Creative Commons mention is for the gopher logo")
src("llama-cpp-docs", "code", "llama.cpp and ggml documentation (server API, GGUF)", "git", GH + "ggml-org/llama.cpp",
    "MIT", ("file", "LICENSE", r"Permission is hereby granted"), "The ggml authors, MIT",
    paths=["docs", "tools/server/README.md", "tools/main/README.md"], exts={".md"})
src("ros2-docs", "code", "ROS 2 documentation", "git", GH + "ros2/ros2_documentation", "CC-BY-4.0",
    ("file", "LICENSE", r"Attribution 4\.0 International"), "Open Robotics, CC BY 4.0", paths=["source"],
    exts={".rst", ".md"})

# --- net ----------------------------------------------------------------------------------------------------
# RFC 768 (UDP), 791 (IP) and 793 (TCP) carry no copyright or distribution notice at all (checked 2026-12-09),
# so they are left out; RFC 9293 replaces 793
# RFC 792 (ICMP) and 826 (ARP) likewise (checked 2026-12-09)
RFCS = [ 1034, 1035, 1918, 2131, 2132, 2460, 3022, 3168, 3986, 4253, 4291, 4632, 4861,
        5321, 5322, 5735, 5905, 6762, 6763, 6890, 7230, 8200, 8446, 8484, 9000, 9110, 9112, 9293]
src("rfcs", "net", "IETF RFCs (IP, TCP, UDP, DNS, DHCP, HTTP, TLS, SSH-adjacent, NTP, mDNS, IPv6)", "url",
    [f"https://www.rfc-editor.org/rfc/rfc{n}.txt" for n in RFCS],
    "IETF Trust (may be copied in full)", ("text", r"Copyright \(c\) \d{4} IETF Trust|Distribution\s+of\s+this\s+memo\s+is\s+unlimited"),
    "IETF Trust; see each RFC's copyright notice",
    note="IETF Trust Legal Provisions 3.c: RFCs may be reproduced and distributed in full, without modification")
src("wireshark-guide", "net", "Wireshark User's Guide", "git", "https://gitlab.com/wireshark/wireshark.git", "GPL-2.0",
    ("file", "COPYING", r"GNU GENERAL PUBLIC LICENSE"), "The Wireshark developers, GPL-2.0",
    paths=["doc/wsug_src"], exts={".adoc"})
src("scapy-docs", "net", "Scapy documentation", "git", GH + "secdev/scapy", "GPL-2.0",
    ("file", "LICENSE", r"GNU GENERAL PUBLIC LICENSE"), "Philippe Biondi and the Scapy community, GPL-2.0",
    paths=["doc/scapy"], exts={".rst"})
src("zeek-docs", "net", "Zeek documentation (log formats)", "git", GH + "zeek/zeek-docs", "CC-BY-4.0",
    ("file", "LICENSE", r"Creative Commons\s+Attribution 4\.0 International"), "The Zeek Project, CC BY 4.0",
    paths=["logs", "scripting", "frameworks"], exts={".rst"})
src("suricata-docs", "net", "Suricata user guide (EVE JSON, rules)", "git", GH + "OISF/suricata", "GPL-2.0",
    ("file", "LICENSE", r"GNU GENERAL PUBLIC LICENSE"), "Open Information Security Foundation, GPL-2.0",
    paths=["doc/userguide"], exts={".rst"})

# --- radio --------------------------------------------------------------------------------------------------
ECFR = "https://www.ecfr.gov/api/versioner/v1/full/{date}/title-47.xml?part="
src("cfr47", "radio", "47 CFR Parts 95, 97 and 15 (FCC rules: CB/FRS/GMRS/MURS, amateur, unlicensed)", "url",
    [ECFR + p for p in ("95", "97", "15")], "public domain (US government)",
    ("usgov", "the Code of Federal Regulations is a US government work (eCFR, govinfo)"), "eCFR, US GPO / FCC")
src("ham-pools", "radio", "NCVEC amateur radio question pools (Technician, General, Extra)", "local",
    "data/ref/ham/pools.json (built by scripts/build_ham_pool.py from ncvec.org)", "public domain",
    ("text", r"."), "NCVEC Question Pool Committee (released into the public domain)",
    note="the NCVEC pools are released into the public domain by the QPC (stated with each pool)")
src("rtl433", "radio", "rtl_433 documentation and supported-device list", "git", GH + "merbanan/rtl_433", "GPL-2.0",
    ("file", "COPYING", r"GNU GENERAL PUBLIC LICENSE"), "rtl_433 contributors, GPL-2.0",
    paths=["docs", "README.md", "conf"], exts={".md", ".conf"})
src("meshtastic-docs", "radio", "Meshtastic documentation", "git", GH + "meshtastic/meshtastic", "GPL-3.0",
    ("file", "LICENSE", r"GNU GENERAL PUBLIC LICENSE\s+Version 3"),
    "Meshtastic LLC and contributors", paths=["docs"], exts={".md", ".mdx"})

# --- security -----------------------------------------------------------------------------------------------
src("attack", "security", "MITRE ATT&CK Enterprise (techniques, software, groups, mitigations)", "url",
    ["https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json",
     "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/LICENSE.txt"],
    "ATT&CK Terms of Use (royalty-free; copies keep MITRE's notice)",
    ("file", "LICENSE.txt", r"(?s)royalty-free license to use ATT&CK.{0,300}?reproduce\s+MITRE's\s+copyright\s+designation"),
    "© The MITRE Corporation. This work is reproduced and distributed with the permission of The MITRE Corporation.")
src("cisa-kev", "security", "CISA Known Exploited Vulnerabilities catalog", "url",
    ["https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"], "CC0-1.0",
    ("usgov", "a CISA (US government) publication; CISA also offers it under CC0"), "CISA")
src("sigma", "security", "Sigma detection rules (Linux and network)", "git", GH + "SigmaHQ/sigma", "DRL-1.1",
    ("file", "LICENSE*", r"Detection Rule License"), "SigmaHQ and the rule authors (DRL 1.1; author names kept per rule)",
    paths=["rules/linux", "rules/network", "rules/web"], exts={".yml"})
src("owasp-cheatsheets", "security", "OWASP Cheat Sheet Series", "git", GH + "OWASP/CheatSheetSeries", "CC-BY-SA-4.0",
    ("file", "LICENSE*", r"Attribution-ShareAlike 4\.0"), "OWASP Foundation, CC BY-SA 4.0", paths=["cheatsheets"], exts={".md"})
src("gtfobins", "security", "GTFOBins", "git", GH + "GTFOBins/GTFOBins.github.io", "GPL-3.0",
    ("file", "LICENSE", r"GNU GENERAL PUBLIC LICENSE\s+Version 3"), "GTFOBins contributors, GPL-3.0",
    paths=["_gtfobins"], exts={".md", ""})

SOURCES = {s["id"]: s for s in S}
PACKS = ["core", "code", "net", "radio", "security"]
