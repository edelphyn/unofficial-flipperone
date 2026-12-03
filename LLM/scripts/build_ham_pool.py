#!/usr/bin/env python3
"""Parse the official US amateur radio exam question pools and FCC Part 97 into JSON.

Sources (all public domain; downloaded to data/ref/ham/raw/):
  - NCVEC Question Pool Committee pools, latest errata:
      Technician (Element 2) 2026-2030, errata Feb 19 2026
      General (Element 3) 2023-2027, 6th errata Feb 4 2026
      Amateur Extra (Element 4) 2024-2028, 4th errata Feb 4 2026
    "The NCVEC Question Pool Committee ... releases ... into the public domain."
  - 47 CFR Part 97 (Amateur Radio Service) from the eCFR API (US federal regulation).

A question block is: "<ID> (<answer>) [<rule ref>]", question text, options A-D, "~~". Only
complete, well-formed blocks are kept (the Extra file opens with errata notes that look like
headers). Withdrawn questions are not in the errata releases' pool text.

Outputs:
  data/ref/ham/pools.json   [{"id","element","pool","subelement","subelement_title","group","group_title",
                              "answer","ref","question","options":{"A".."D"},"answer_text","figure"}]
  data/ref/ham/part97.json  [{"section","title","text"}]

  envs/train/bin/python scripts/build_ham_pool.py
"""
import html
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/ref/ham/raw"
POOLS = [("tech_2026-2030.docx", "Technician", "Element 2", "2026-2030"),
         ("general_2023-2027.docx", "General", "Element 3", "2023-2027"),
         ("extra_2024-2028.docx", "Amateur Extra", "Element 4", "2024-2028")]
HEAD = re.compile(r"^([TGE]\d[A-Z]\d\d)\s*\(([A-D])\)\s*(?:\[(.*?)\])?\s*$")
OPT = re.compile(r"^([A-D])\.\s*(.*)$")
SUBEL = re.compile(r"^SUBELEMENT\s+([TGE]\d)\s*[-–]\s*(.*?)(?:\s*\[.*)?$")
GROUP = re.compile(r"^([TGE]\d[A-Z])\s*[-–]\s*(.*)$")
FIG = re.compile(r"\bfigures?\s+([TGE]-?\d(?:-\d)?)\b", re.I)  # "Figure T-1", "G7-1", "E5-1"


def paragraphs(path):
    x = zipfile.ZipFile(path).read("word/document.xml").decode()
    out = []
    for p in re.findall(r"<w:p[ >].*?</w:p>", x, re.S):
        t = "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", p))
        t = html.unescape(t).strip()
        if t:
            out.append(t)
    return out


def parse_pool(fname, name, element, years):
    ps = paragraphs(RAW / fname)
    subel, group, out, seen = {}, {}, {}, set()
    cur_sub = cur_grp = None
    i = 0
    while i < len(ps):
        t = ps[i]
        if (m := SUBEL.match(t)):
            cur_sub = m.group(1)
            subel[cur_sub] = m.group(2).strip()
        elif (m := GROUP.match(t)) and not HEAD.match(t):
            cur_grp = m.group(1)
            group[cur_grp] = m.group(2).strip()
        elif (m := HEAD.match(t)) and i + 6 < len(ps):
            block = ps[i + 1:i + 7]
            opts = [OPT.match(b) for b in block[1:5]]
            if all(opts) and [o.group(1) for o in opts] == list("ABCD") and block[5] == "~~":
                qid, ans, ref = m.group(1), m.group(2), (m.group(3) or "").strip()
                options = {o.group(1): o.group(2).strip() for o in opts}
                q = block[0]
                fig = FIG.search(q)
                out[qid] = {"id": qid, "element": element, "pool": f"{name} {years}",
                            "subelement": qid[:2], "group": qid[:3], "answer": ans, "ref": ref,
                            "question": q, "options": options, "answer_text": options[ans],
                            "figure": fig.group(1).upper() if fig else None}
                seen.add(qid)
                i += 7
                continue
        i += 1
    for r in out.values():
        r["subelement_title"] = subel.get(r["subelement"], "")
        r["group_title"] = group.get(r["group"], "")
    return list(out.values())


def parse_part97():
    x = (RAW / "part97.xml").read_text()
    out = []
    for m in re.finditer(r'<DIV8 N="([^"]+)"[^>]*>(.*?)</DIV8>', x, re.S):
        body = m.group(2)
        head = re.search(r"<HEAD>(.*?)</HEAD>", body, re.S)
        title = html.unescape(re.sub(r"<[^>]+>", "", head.group(1))).strip() if head else ""
        body = re.sub(r"<HEAD>.*?</HEAD>", "", body, flags=re.S)
        body = re.sub(r"</(P|FP|TR|ROW|HD|LI)>", "\n", body)
        body = re.sub(r"<(ENT|TD|TH)[^>]*>", " | ", body)
        text = html.unescape(re.sub(r"<[^>]+>", "", body))
        text = re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n", text)).strip()
        out.append({"section": m.group(1).replace("§", "").strip(), "title": title, "text": text})
    return out


def main():
    allq = []
    for f, name, el, yrs in POOLS:
        qs = parse_pool(f, name, el, yrs)
        figs = sum(1 for q in qs if q["figure"])
        print(f"{name} {yrs}: {len(qs)} questions, {len(set(q['subelement'] for q in qs))} subelements, "
              f"{figs} reference a figure")
        allq += qs
    (ROOT / "data/ref/ham/pools.json").write_text(json.dumps(allq, indent=1, ensure_ascii=False))
    p97 = parse_part97()
    (ROOT / "data/ref/ham/part97.json").write_text(json.dumps(p97, indent=1, ensure_ascii=False))
    print(f"Part 97: {len(p97)} sections, {sum(len(s['text']) for s in p97)} chars")


if __name__ == "__main__":
    main()
