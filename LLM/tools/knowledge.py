#!/usr/bin/env python3
"""On-device knowledge base for the Flipper One assistant: the `knowledge` tool.

SQLite FTS5 with BM25 ranking: no embedding model in RAM, fast on Cortex-A72, and strong on the
exact terms technical lookups depend on (flags, CVE IDs, part numbers, register addresses).

Two stores:
  base   read-only reference corpus built by scripts/build_knowledge.py (man pages, tldr,
         Flipper docs, CVE records, ...)
  notes  what the assistant saves with action=add (persistent file on the device; an
         in-memory store per sample during data generation so samples can't see each other)

Result contract (data/tools/result_formats.json):
  search: {"results": [{"id", "source", "title", "text"}], "total": N}
  add:    {"ok": true, "id": "note:<n>"}
"""
import json
import re
import sqlite3
import sys
from pathlib import Path

SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(
    source UNINDEXED, title, text, tags, tokenize = 'unicode61 tokenchars ''-_.:/''');
"""
MAX_TEXT = 900          # characters per returned passage
STOP = set("a an and are as at be by can do for from how i in is it me my of on or show "
           "the this to what when where which who why with you your".split())


def connect(path, readonly=False):
    if readonly:
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    else:
        db = sqlite3.connect(str(path), check_same_thread=False)
        db.executescript(SCHEMA)
    return db


def fts_query(q):
    """Free text -> FTS5 query: exact phrase boost OR'd with individual terms."""
    terms = [t for t in re.findall(r"[\w][\w\-_.:/]*", q.lower()) if t not in STOP]
    if not terms:
        return None
    quoted = [f'"{t}"' for t in dict.fromkeys(terms)]
    phrase = f'"{" ".join(terms)}"' if len(terms) > 1 else None
    return " OR ".join(([phrase] if phrase else []) + quoted)


class Knowledge:
    def __init__(self, base_path, notes_path=":memory:"):
        self.base = connect(base_path, readonly=True) if base_path and Path(base_path).exists() else None
        self.notes = connect(notes_path)

    def _search(self, db, prefix, q, source, limit):
        sql = ("SELECT rowid, source, title, snippet(docs, 2, '', '', ' … ', 64), bm25(docs, 0, 4.0, 1.0, 2.0) "
               "FROM docs WHERE docs MATCH ?")
        args = [q]
        if source:
            sql += " AND source = ?"
            args.append(source)
        sql += " ORDER BY bm25(docs, 0, 4.0, 1.0, 2.0) LIMIT ?"
        args.append(limit)
        try:
            rows = db.execute(sql, args).fetchall()
        except sqlite3.OperationalError:
            return []
        return [{"id": f"{prefix}:{r[0]}", "source": r[1], "title": r[2],
                 "text": r[3][:MAX_TEXT], "_score": r[4]} for r in rows]

    def search(self, query, source=None, limit=5):
        limit = max(1, min(int(limit or 5), 10))
        q = fts_query(query or "")
        if q is None:
            return {"error": "bad_query", "detail": "query has no searchable terms"}
        hits = []
        if self.base and source != "notes":
            hits += self._search(self.base, "doc", q, source, limit)
        if source in (None, "notes"):
            hits += self._search(self.notes, "note", q, None, limit)
        hits.sort(key=lambda h: h["_score"])
        for h in hits:
            h.pop("_score")
        return {"results": hits[:limit], "total": len(hits)}

    def add(self, title, text, tags=None):
        if not title or not text:
            return {"error": "bad_note", "detail": "title and text are required"}
        cur = self.notes.execute("INSERT INTO docs(source, title, text, tags) VALUES ('notes', ?, ?, ?)",
                                 (title[:200], text[:20000], " ".join(tags or [])))
        self.notes.commit()
        return {"ok": True, "id": f"note:{cur.lastrowid}"}

    def call(self, args):
        action = args.get("action")
        if action == "search":
            return self.search(args.get("query", ""), args.get("source"), args.get("limit", 5))
        if action == "add":
            return self.add(args.get("title", ""), args.get("text", ""), args.get("tags"))
        return {"error": "bad_action", "detail": "action must be search or add"}


if __name__ == "__main__":
    kb = Knowledge(sys.argv[1])
    print(json.dumps(kb.call(json.loads(sys.argv[2])), indent=1, ensure_ascii=False))
