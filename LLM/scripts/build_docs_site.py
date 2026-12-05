#!/usr/bin/env python3
"""Build the static documentation site (a Hugging Face static Space) from the Markdown docs.

  envs/train/bin/python scripts/build_docs_site.py --out site/    # build
  envs/train/bin/python scripts/build_docs_site.py --out site/ --publish   # build + upload

Pages: overview (model lineup, from release/cards/common.md), tools (from build_cards), training
your own model (docs/CUSTOM_MODELS.md) and data sources (docs/DATA_SOURCES.md). Everything is
plain HTML + one stylesheet: no JavaScript, no external assets.
"""
import argparse
import html
import re
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.argv, _argv = sys.argv[:1], sys.argv
import build_cards  # noqa: E402
sys.argv = _argv

SPACE = "espressocheese/flipper-one-assistant-docs"
CODE = "https://github.com/Ethereal-Delphyn-Development/unofficial-flipperone/tree/LLM/LLM"
COLLECTION = "https://huggingface.co/collections/espressocheese/flipper-one-assistant-6b10e0f9d6be6ba9e1f2fcdd"
PAGES = [  # (file, nav title, page title)
    ("index.html", "Overview", "Flipper One Assistant"),
    ("tools.html", "Tools", "Tools"),
    ("train-your-own.html", "Train your own", "Training on a different base model"),
    ("data-sources.html", "Data sources", "Training data sources"),
]
LINKS = {"CUSTOM_MODELS.md": "train-your-own.html", "DATA_SOURCES.md": "data-sources.html",
         "#tools": "tools.html"}

CSS = """
:root{--bg:#fbfbf9;--fg:#1d1d1b;--muted:#5d5d58;--line:#e3e2dc;--card:#ffffff;--accent:#c2410c;--code:#f1f0ea}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--fg:#ecebe6;--muted:#a3a29b;--line:#2e2d2a;--card:#1c1c1a;--accent:#fb923c;--code:#242422}}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{border-bottom:1px solid var(--line);background:var(--card)}
.bar{max-width:920px;margin:0 auto;padding:14px 16px;display:flex;flex-wrap:wrap;gap:6px 22px;align-items:baseline}
.brand{font-weight:650;color:var(--fg);text-decoration:none;margin-right:auto}
nav a{color:var(--muted);text-decoration:none;font-size:15px}
nav a:hover,nav a[aria-current]{color:var(--accent)}
nav{display:flex;flex-wrap:wrap;gap:4px 18px}
main{max-width:920px;margin:0 auto;padding:28px 16px 64px}
h1{font-size:30px;line-height:1.2;margin:4px 0 18px}
h2{font-size:22px;margin:40px 0 10px;padding-top:8px;border-top:1px solid var(--line)}
h3{font-size:18px;margin:28px 0 8px}
a{color:var(--accent)}
p,li{max-width:72ch}
code{font:13.5px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:var(--code);padding:1px 5px;border-radius:4px}
pre{background:var(--code);padding:14px 16px;border-radius:8px;overflow-x:auto}
pre code{padding:0;background:none}
.table{overflow-x:auto;margin:14px 0;border:1px solid var(--line);border-radius:8px;background:var(--card)}
table{border-collapse:collapse;width:100%;font-size:14.5px}
th,td{text-align:left;vertical-align:top;padding:8px 12px;border-bottom:1px solid var(--line)}
th{font-weight:600;background:var(--code)}
tr:last-child td{border-bottom:0}
footer{max-width:920px;margin:0 auto;padding:0 16px 40px;color:var(--muted);font-size:14px}
"""


def gfm_lists(md):
    """GitHub/HF Markdown starts a list right after a paragraph line; Python-Markdown needs a
    blank line first (outside code fences)."""
    out, fence, prev = [], False, ""
    for line in md.splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
        is_item = bool(re.match(r"\s*([-*+]|\d+\.)\s", line))
        if not fence and is_item and prev.strip() and not re.match(r"\s*([-*+]|\d+\.)\s", prev) \
                and not prev.startswith(" ") and not prev.lstrip().startswith("|"):
            out.append("")
        out.append(line)
        prev = line
    return "\n".join(out) + "\n"


def page(fname, body_md, title):
    body = markdown.markdown(gfm_lists(body_md), extensions=["tables", "fenced_code", "toc", "sane_lists"])
    for a, b in LINKS.items():
        body = body.replace(f'href="{a}"', f'href="{b}"').replace(f'href="{a}#', f'href="{b}#')
    body = re.sub(r"<table>", '<div class="table"><table>', body).replace("</table>", "</table></div>")
    nav = "".join(f'<a href="{f}"{" aria-current=page" if f == fname else ""}>{n}</a>' for f, n, _ in PAGES)
    h1 = "" if body.lstrip().startswith("<h1") else f"<h1>{html.escape(title)}</h1>"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><link rel="stylesheet" href="style.css"></head><body>
<header><div class="bar"><a class="brand" href="index.html">Flipper One Assistant</a><nav>{nav}</nav></div></header>
<main>{h1}{body}</main>
<footer>Independent community project, not affiliated with or endorsed by Flipper Devices.
<a href="{CODE}">Source code</a> (Apache-2.0) · <a href="{COLLECTION}">Models</a></footer>
</body></html>"""


def overview():
    common = (ROOT / "release/cards/common.md").read_text()
    common = common.split("{tools}")[0].replace("## Project\n", "")
    common = common.replace("[Tools](#tools)", "[Tools](tools.html)")
    return ("Local assistant models for the Flipper One (RK3576, Debian 13): a small default model "
            "that's always loaded and a bigger one it can hand off to, sized per RAM tier.\n\n"
            f"**[All models on Hugging Face]({COLLECTION})** · **[Source code]({CODE})**\n\n" + common)


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    tools = build_cards.tools_section()
    tools = re.sub(r"^## Tools\s*\n", "", tools)
    src = {"index.html": overview(), "tools.html": tools,
           "train-your-own.html": (ROOT / "docs/CUSTOM_MODELS.md").read_text(),
           "data-sources.html": (ROOT / "docs/DATA_SOURCES.md").read_text()}
    for f, _, title in PAGES:
        (out / f).write_text(page(f, src[f], title))
    (out / "style.css").write_text(CSS.strip() + "\n")
    (out / "README.md").write_text(f"""---
title: Flipper One Assistant docs
emoji: 📟
colorFrom: gray
colorTo: yellow
sdk: static
pinned: false
license: apache-2.0
short_description: Docs for the Flipper One assistant models
---
Documentation site for the Flipper One assistant models. Built from {CODE} by
`scripts/build_docs_site.py`; edit the Markdown there, not these files.
""")
    print("built", ", ".join(p.name for p in sorted(out.iterdir())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "site"))
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    build(out)
    if a.publish:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(SPACE, repo_type="space", space_sdk="static", exist_ok=True)
        api.upload_folder(repo_id=SPACE, repo_type="space", folder_path=str(out),
                          commit_message="Rebuild docs site")
        print(f"published https://huggingface.co/spaces/{SPACE}")


if __name__ == "__main__":
    main()
