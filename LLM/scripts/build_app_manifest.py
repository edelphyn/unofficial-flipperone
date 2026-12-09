#!/usr/bin/env python3
"""Write app/manifest.json: what the Delphyn app (app/delphyn.py) installs and runs.

The app fetches this file from the code repo on every setup/start, so models, engine pins,
knowledge datasets and the trained prompt/tools can change without anyone re-downloading the app.

  python3 scripts/build_app_manifest.py            # writes app/manifest.json
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_cards  # noqa: E402
import release_v01 as R  # noqa: E402

APP_VERSION = "0.1.0"
LLAMA_CPP_BUILD = "b13016"  # official llama.cpp release the app downloads (tested with the v0.1 GGUFs)
APP_BASE = "https://raw.githubusercontent.com/Ethereal-Delphyn-Development/unofficial-flipperone/LLM/LLM/app"  # the code lives on GitHub (user 2026-12-05)

# Card key -> (fine-tune key, role). The GGUF a card key runs on a PC: its own file, or (Mini Pacific /
# Mini Atlantic, which ship NPU builds only) the same fine-tune's GGUF from another repo.
CARD_TO_MODEL = {k: m for m, s in R.SPEC.items() for ks in s["gguf"].values() for k in ks}
for m, s in R.SPEC.items():
    for k in s.get("rkllm", []):
        CARD_TO_MODEL.setdefault(k, m)
TIERS = [("nano", "Nano (4 GB RAM)"), ("micro", "Micro (8 GB RAM)"), ("mini", "Mini (16 GB RAM)")]
OCEANS = [("pacific", "default"), ("atlantic", "default"), ("arctic", "escalation"), ("antarctic", "escalation")]
# Chat sampling. Our evaluations used greedy decoding (Gemma: Google's settings); greedy can loop in
# open chat, so the app uses each upstream's recommended chat settings (changeable in the UI).
SAMPLING = {
    "gemma": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
    "e4b": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
    "gemma26": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
    "lfm25": {"temperature": 0.3, "min_p": 0.15, "repeat_penalty": 1.05},
    "lfm3": {"temperature": 0.3, "min_p": 0.15, "repeat_penalty": 1.05},
    "granite": {"temperature": 0.2, "top_p": 0.95},
    "dory": {"temperature": 0.6, "top_p": 0.95},
    "inkling": {"temperature": 0.7, "top_p": 0.95},
    "ultra": {"temperature": 1.0, "top_k": 20, "top_p": 1.0},  # Poolside's generation_config
}
ROLE_TEXT = {
    "default": "Everyday model for this size: quick, short answers; searches the knowledge base when it needs to.",
    "escalation": "The larger model for this size, for harder questions: better answers, slower and needs more memory.",
}
TEMPLATE_KWARGS = {"dory": {"enable_thinking": False}, "ultra": {"enable_thinking": False},
                   "granite": {"enable_thinking": False}}  # as in training (train_sft CFG)
KB_SOURCES = [  # (dataset id, KB source label, license summary)
    ("delphyn-kb-cve", "cve", "Public domain (NIST NVD)"),
    ("delphyn-kb-tldr", "tldr", "CC-BY-4.0 (tldr-pages contributors)"),
    ("delphyn-kb-flipper-code", "flipper-code", "Per repository: GPL-3.0, MIT or CERN-OHL-P-2.0"),
    ("delphyn-kb-flipper-zero", "flipper-zero", "Apache-2.0 (written for this project)"),
    ("delphyn-kb-ham", "ham", "Public domain (NCVEC question pools, 47 CFR Part 97)"),
    ("delphyn-kb-ros", "ros", "CC-BY-4.0 (ROS 2 docs), Apache-2.0 / BSD (code, interfaces)"),
    ("delphyn-kb-lang-docs", "lang-docs", "MIT/Apache-2.0 (Rust docs), PSF-2.0 (Python docs)"),
]
# Not redistributable (no license, or no-derivatives): the app builds these on the user's machine.
KB_LOCAL = [
    {"source": "man", "kind": "man", "note": "Man pages of the programs installed on this computer (Linux/macOS)."},
    {"source": "flipper-one", "kind": "github_zip", "repo": "flipperdevices/flipperone-docs", "branch": "HEAD",
     "subdir": "docs", "exts": [".md"], "title": "Flipper One docs: ",
     "note": "Flipper One docs, fetched from GitHub on this computer (no license: never redistributed)."},
    {"source": "ros", "kind": "github_zip", "repo": "micro-ROS/micro-ros.github.io", "branch": "HEAD",
     "subdir": "_docs", "exts": [".md"], "title": "micro-ROS: ",
     "note": "micro-ROS docs (CC BY-ND 4.0), fetched and indexed on this computer only."},
]


def main():
    system = None
    for line in (ROOT / "data/sft/gemma.jsonl").open():
        r = json.loads(line)
        m = r["messages"][0]
        if m["role"] == "system":
            system = m["content"]
            break
    names = [t["function"]["name"] for t in json.loads((ROOT / "data/tools/tools.json").read_text())]
    all_tools = {t["function"]["name"]: t for t in json.loads((ROOT / "data/tools/tools.json").read_text())}
    tools = [all_tools[n] for n in names if n != "escalate"]  # escalation between models: not in this app yet
    base_ids = {}  # fine-tune -> upstream HF id, from whichever card names it
    for k, m in CARD_TO_MODEL.items():
        mt = re.search(r"fine-tune of \[([^\]]+)\]", (ROOT / f"release/cards/{k}.md").read_text())
        if mt:
            base_ids.setdefault(m, mt.group(1))
    SCHED = R.schedule()
    models = []
    for tier, tier_label in TIERS:
        for ocean, role in OCEANS:
            repo_name = f"delphyn-{tier}-{ocean}"
            key = next(k for k, v in build_cards.REPOS.items() if v == repo_name)
            m = CARD_TO_MODEL[key]
            s = R.SPEC[m]
            own = [(q, k) for q, ks in s["gguf"].items() for k in ks if k == key]
            if own:
                q, src_key = own[0]
            else:  # NPU-only repo: the highest-precision GGUF of the same fine-tune
                q, ks = next(iter(s["gguf"].items()))
                src_key = ks[0]
            card = (ROOT / f"release/cards/{key}.md").read_text()
            title = re.search(r"^# (.+)$", card, re.M).group(1)
            base_id = re.search(r"fine-tune of \[([^\]]+)\]", card)
            up_lic = re.search(r"released under the\s+\[([^\]]+)\]", card)
            src_repo = build_cards.REPOS[src_key]
            stem = "-".join(p.capitalize() for p in src_repo.split("-"))
            entry = {
                "id": f"{tier}-{ocean}", "name": title, "tier": tier_label, "role": role, "base": s["name"],
                "repo": f"{R.OWNER}/{src_repo}", "file_regex": rf"^{re.escape(stem)}-v(\d+(?:\.\d+)*)-{re.escape(q)}\.gguf$",
                "quant": q, "engine": "dory" if m == "dory" else "llama.cpp",
                # current release (release/schedule.json) or a later one: shown as "coming soon" until uploaded
                "planned": R.VERSION if m in SCHED else "later",
                "sampling": SAMPLING[m], "template_kwargs": TEMPLATE_KWARGS.get(m, {}),
                "model_page": f"https://huggingface.co/{R.OWNER}/{repo_name}",
                "base_model": base_id.group(1) if base_id else base_ids.get(m, s["name"]),
                "about": ROLE_TEXT[role],
                "license": "CC BY-NC 4.0 (non-commercial)"
                           + (f"; the upstream {up_lic.group(1)} also applies" if up_lic else ""),
            }
            if s.get("inkling"):  # built-in draft head; enabled once measured (scripts/bench_draft.py)
                entry["draft"] = {"file": R.INKLING_DRAFT.name, "spec_type": "draft-dspark", "enabled": False}
            if src_key != key:
                other = re.search(r"^# (.+)$", (ROOT / f"release/cards/{src_key}.md").read_text(), re.M).group(1)
                entry["shares_file_with"] = build_cards.REPOS[src_key].replace("delphyn-", "")
                entry["note"] = (f"On the Flipper One this model runs on the NPU. On a computer it runs as the same "
                                 f"fine-tune's GGUF, shared with {other}.")
            models.append(entry)
    import ultra_spec
    models += [ultra_entry(SCHED, k) for k in ultra_spec.ORDER]
    manifest = {
        "schema": 1, "app_version": APP_VERSION, "release": R.VERSION,
        "app_files": {f: f"{APP_BASE}/{f}"
                      for f in ("delphyn.py", "install.sh", "install.ps1")},
        "engine": {"llama_cpp_build": LLAMA_CPP_BUILD,
                   "releases": "https://github.com/ggml-org/llama.cpp/releases/download/{build}/{asset}",
                   # Dory's architecture is not in a llama.cpp release yet: the app shows those models as
                   # not supported. When a release supports it, set the build here and bump llama_cpp_build;
                   # every installed app picks it up on its next start.
                   "dory": {"supported_from_build": None,
                            # built from source on Linux/macOS: the commit the Delphyn Dory GGUFs are made with
                            "source": {"repo": "brianchmielNV/llama.cpp", "sha": dory_sha(),
                                       "pr": "https://github.com/ggml-org/llama.cpp/pull/30306"},
                            "loops": {"min": 1, "max": 4, "default": 2}}},
        "context": 8192,
        "system_prompt": system,
        "tools": tools,
        "not_implemented": ("The {tool} tool is not available in this preview app yet (only knowledge works). "
                            "Tell the user it isn't available yet and help as well as you can without it."),
        "models": models,
        "knowledge": {"datasets": [{"repo": f"{R.OWNER}/{d}", "source": s, "license": lic} for d, s, lic in KB_SOURCES],
                      "local": KB_LOCAL},
    }
    embed_ui()
    out = ROOT / "app/manifest.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out}: {len(models)} models, {len(tools)} tools, {len(KB_SOURCES)} datasets")
    for e in models:
        print(f"  {e['name']:24s} {e['repo']:40s} {e['quant']:8s} {e.get('note', '')[:60]}")


def ultra_entry(sched, key="ultra"):
    """A Delphyn Ultra model (ultra_spec.py: Atlantic = Laguna S 2.1, Pacific = gpt-oss-120b, Indian = Mistral Small 4)
    for 80 GB machines such as a Tiiny: its own tier in the app. Trained on the Mac (train_ultra.py, STRICT 2-hour
    cap); the GGUF's quantization is chosen after measuring, so the file pattern accepts any quant tag."""
    import ultra_spec
    sp = ultra_spec.spec(key)
    card = (ROOT / f"release/cards/{key}.md").read_text()
    stem = R.file_stem(key).removesuffix(f"-{R.VERSION}")
    return {
        "id": key, "name": re.search(r"^# (.+)$", card, re.M).group(1), "tier": "Ultra (80 GB RAM)",
        "role": "escalation", "base": sp["label"],
        "repo": f"{R.OWNER}/{build_cards.REPOS[key]}",
        # one file or a split GGUF (the Hub's 50 GB file limit): the pattern matches part 1
        "file_regex": rf"^{re.escape(stem)}-v(\d+(?:\.\d+)*)-[A-Za-z0-9_]+(?:-00001-of-\d{{5}})?\.gguf$",
        "quant": "4-bit", "engine": "llama.cpp",
        "mem_overhead_gb": 8,  # 8K-context cache + compute buffers + OS, on top of the file (checked on the Mac)
        "planned": R.VERSION if key in json.loads(R.SCHEDULE.read_text()).get("order", []) else "later",
        "sampling": sp["sampling"], "template_kwargs": sp["template_kwargs"],
        "model_page": f"https://huggingface.co/{R.OWNER}/{build_cards.REPOS[key]}",
        "base_model": sp["base_repo"],
        "about": f"One of the three biggest Delphyn models ({sp['label']} by {sp['maker']}, a mixture of experts), for "
                 "machines with 80 GB of memory such as a Tiiny. Trained for at most 2 hours, strictly.",
        "license": f"CC BY-NC 4.0 (non-commercial); the upstream {sp['upstream_license_name']} also applies",
    }


def dory_sha():
    """Commit of tools/llama.cpp-dory (release_v01 builds the Dory GGUFs with it)."""
    import subprocess
    return subprocess.run(["git", "-C", str(ROOT / "tools/llama.cpp-dory"), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def embed_ui():
    """Copy app/ui.html into app/delphyn.py, so the app stays one file."""
    ui = (ROOT / "app/ui.html").read_text()
    assert '"""' not in ui
    app = ROOT / "app/delphyn.py"
    src = app.read_text()
    a = src.index('UI_HTML = r"""') + len('UI_HTML = r"""')
    b = src.index('"""', a)
    app.write_text(src[:a] + ui + src[b:])


if __name__ == "__main__":
    main()
