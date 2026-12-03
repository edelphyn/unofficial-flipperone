"""Near-duplicate index of user requests across every generation round.

The generator runs in rounds (generate ~3K -> train -> evaluate -> generate more), each writing
a new file under data/gen/. Before a request is rolled out it is checked against every request
accepted in ANY round (and claimed earlier in this run), so the same request, or a paraphrase
of it, is never generated twice.

Similarity: cosine of IBM granite-embedding-small-english-r2 sentence embeddings (47M params,
Apache-2.0, CPU; 50K case-preserving BPE vocabulary, so flags like -sV vs -sv stay distinct).
DUP_T = 0.96 was picked by reading pairs from every round, band by band (2026-12-03; it replaced
bge-small at 0.93, which catches the same pairs plus paraphrases bge missed): at >= 0.96 they are the same
request reworded ("Give me the Flipper Zero's device info and list the storage contents" vs "need
a quick inventory of the Flipper Zero: device info and storage listing"); below it they are
different asks about the same lab fixture (binwalk the sysupgrade image vs vet it before
flashing). Word overlap alone could not separate these. If the embedding model can't load, a
lexical fallback (word 3-gram / word-set Jaccard) is used.

Embeddings are cached in data/gen/.cache/prompt_emb.granite.npz (keyed by text hash), so startup over
many rounds stays fast. The mix builder can reuse this for cross-source dedup.
"""
import collections
import hashlib
import json
import re
import threading
from pathlib import Path

import numpy as np

EMB_MODEL = str(Path(__file__).resolve().parent.parent / "models/granite-embedding-small-english-r2")
EMB_NAME = "granite-embedding-small-english-r2"  # for stats / docs
DUP_T = 0.96
SHINGLE_T, WORDS_T = 0.45, 0.8   # lexical fallback only
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data/gen/.cache/prompt_emb.granite.npz"  # per model: never mix vectors


def words(text):
    return re.sub(r"[^a-z0-9.]+", " ", text.lower().replace("’", "'").replace("'", "")).split()


def shingles(w, n=3):
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def user_text(rec):
    return next((m["content"] for m in rec.get("messages", []) if m.get("role") == "user"), None)


def key(text):
    return hashlib.sha1(text.encode()).hexdigest()[:16]


class Embedder:
    def __init__(self, threads=4):
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(threads)  # small CPU share: other jobs own the GPU and most cores
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(EMB_MODEL)
        self.model = AutoModel.from_pretrained(EMB_MODEL, dtype=torch.float32).eval()
        self.cache = {}
        if CACHE.exists():
            z = np.load(CACHE)
            self.cache = dict(zip(z["keys"].tolist(), z["vecs"]))
        self.dirty = False

    def __call__(self, texts):
        missing = [t for t in dict.fromkeys(texts) if key(t) not in self.cache]
        with self.torch.no_grad():
            for i in range(0, len(missing), 64):
                b = self.tok(missing[i:i + 64], padding=True, truncation=True, max_length=512,
                             return_tensors="pt")
                e = self.torch.nn.functional.normalize(self.model(**b).last_hidden_state[:, 0], dim=-1)
                for t, v in zip(missing[i:i + 64], e.numpy().astype(np.float16)):
                    self.cache[key(t)] = v
                self.dirty = True
        return np.stack([self.cache[key(t)] for t in texts]).astype(np.float32) if texts else \
            np.zeros((0, 384), np.float32)

    def save(self):
        if self.dirty:
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            tmp = CACHE.with_suffix(".tmp.npz")
            np.savez(tmp, keys=np.array(list(self.cache)), vecs=np.stack(list(self.cache.values())))
            tmp.replace(CACHE)
            self.dirty = False


class PromptIndex:
    def __init__(self, use_embeddings=True):
        self.lock = threading.Lock()
        self.texts, self.cats, self.lex = [], [], []
        self.alive = []
        self.by_cat = collections.defaultdict(list)
        self.vecs = np.zeros((0, 384), np.float32)
        self.emb = None
        if use_embeddings:
            try:
                self.emb = Embedder()
            except Exception as e:  # noqa: BLE001
                print(f"prompt_index: embeddings unavailable ({e}); using lexical dedup", flush=True)

    def load(self, paths):
        recs = []
        for p in paths:
            for line in Path(p).open():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (u := user_text(rec)):
                    recs.append((rec.get("category", "?"), u))
        if self.emb:
            self.vecs = np.concatenate([self.vecs, self.emb([u for _, u in recs])])
            self.emb.save()
        for c, u in recs:
            self._add(c, u, vec=None)
        return len(recs)

    def _add(self, category, text, vec):
        w = words(text)
        self.by_cat[category].append(len(self.texts))
        self.texts.append(text)
        self.cats.append(category)
        self.lex.append((shingles(w), set(w)))
        self.alive.append(True)
        if vec is not None:
            self.vecs = np.concatenate([self.vecs, vec[None]])

    def _find(self, text, vec):
        if vec is not None and len(self.vecs):
            sims = self.vecs @ vec
            sims[~np.array(self.alive)] = -1
            i = int(sims.argmax())
            return (self.texts[i], float(sims[i])) if sims[i] >= DUP_T else None
        w = words(text)
        s, ws = shingles(w), set(w)
        for i, (os_, ow) in enumerate(self.lex):
            if self.alive[i] and (len(s & os_) / len(s | os_) >= SHINGLE_T
                                  or len(ws & ow) / max(1, len(ws | ow)) >= WORDS_T):
                return self.texts[i], None
        return None

    def claim(self, category, text):
        """Atomically check and reserve a request. Returns (duplicate_text, similarity) if it
        repeats an earlier request, else None (it is then reserved, so parallel workers can't
        take a paraphrase of it)."""
        vec = self.emb([text])[0] if self.emb else None
        with self.lock:
            dup = self._find(text, vec)
            if dup is None:
                self._add(category, text, vec)
            return dup

    def release(self, text):
        """Un-reserve a request whose rollout was rejected, so a later paraphrase may try again."""
        with self.lock:
            for i in range(len(self.texts) - 1, -1, -1):
                if self.alive[i] and self.texts[i] == text:
                    self.alive[i] = False
                    return

    def examples(self, category, k, rng):
        """k random requests already covered in this category (to steer the teacher away)."""
        with self.lock:
            ids = [i for i in self.by_cat.get(category, []) if self.alive[i]]
            return [self.texts[i] for i in rng.sample(ids, min(k, len(ids)))]

    def save(self):
        if self.emb:
            with self.lock:
                self.emb.save()


def round_files(gen_dir=ROOT / "data/gen"):
    """Every accepted-sample file in data/gen (all rounds), skipping reject logs."""
    return sorted(p for p in Path(gen_dir).rglob("*.jsonl") if not p.name.endswith(".rejects.jsonl"))


if __name__ == "__main__":
    import sys
    idx = PromptIndex()
    dups = 0
    files = [Path(a) for a in sys.argv[1:]] or round_files()
    if idx.emb:  # embed everything in batches first (claims then hit the cache)
        idx.emb([u for p in files for line in p.open() if (u := user_text(json.loads(line)))])
    for p in files:
        for line in p.open():
            rec = json.loads(line)
            u = user_text(rec)
            if u and (d := idx.claim(rec.get("category", "?"), u)):
                dups += 1
                sim = f"{d[1]:.3f}" if d[1] is not None else "lexical"
                print(f"{p.stem} [{sim}]: {u[:90]!r}\n   ~ {d[0][:90]!r}")
    idx.save()
    print(f"{sum(idx.alive)} unique requests, {dups} near-duplicates")
