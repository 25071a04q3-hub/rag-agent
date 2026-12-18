"""Vector + keyword index with persistence, written from scratch."""
import json, math, os, re
from collections import Counter
import numpy as np
from .chunker import Chunk


def tokenize(s):
    return re.findall(r"\w+", s.lower())


class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b

    def build(self, docs_tokens):
        self.tf = [Counter(d) for d in docs_tokens]
        self.dl = np.array([len(d) for d in docs_tokens], dtype=np.float32)
        self.avg = float(self.dl.mean()) if len(self.dl) else 0.0
        df = Counter(t for d in self.tf for t in d)
        n = len(docs_tokens)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, q_tokens):
        s = np.zeros(len(self.tf), dtype=np.float32)
        for t in set(q_tokens):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t)
                if f:
                    s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avg))
        return s


class VectorStore:
    def __init__(self, embedder):
        self.emb, self.chunks = embedder, []
        self.vecs = np.zeros((0, embedder.dim), dtype=np.float32)
        self.bm25, self._dirty = BM25(), True

    # ---- indexing
    def add(self, chunks: list[Chunk]):
        for c in chunks:
            c.id = len(self.chunks)
            self.chunks.append(c)
        if chunks:
            self.vecs = np.vstack([self.vecs, self.emb.encode([c.text for c in chunks])])
            self._dirty = True

    def remove_source(self, source):
        keep = [i for i, c in enumerate(self.chunks) if c.source != source]
        self.chunks = [self.chunks[i] for i in keep]
        self.vecs = self.vecs[keep] if keep else np.zeros((0, self.emb.dim), np.float32)
        for i, c in enumerate(self.chunks):
            c.id = i
        self._dirty = True

    def sources(self):
        return sorted({c.source for c in self.chunks})

    def _ensure_bm25(self):
        if self._dirty:
            self.bm25.build([tokenize(c.text) for c in self.chunks])
            self._dirty = False

    # ---- search
    def search(self, query, k=6, sources=None, rrf_k=60):
        """Hybrid: dense cosine + BM25, fused with reciprocal rank fusion."""
        if not self.chunks:
            return []
        self._ensure_bm25()
        mask = np.ones(len(self.chunks), bool)
        if sources:
            mask = np.array([c.source in sources for c in self.chunks])
        dense = self.vecs @ self.emb.encode([query], is_query=True)[0]
        sparse = self.bm25.scores(tokenize(query))
        fused = np.zeros(len(self.chunks))
        for sc in (dense, sparse):
            order = [i for i in np.argsort(-sc) if mask[i] and (sc[i] > 0 or sc is dense)]
            for rank, i in enumerate(order[:50]):
                fused[i] += 1.0 / (rrf_k + rank + 1)
        top = [i for i in np.argsort(-fused) if mask[i] and fused[i] > 0][:k * 3]
        return self._mmr(top, dense, k)

    def _mmr(self, cand, dense, k, lam=0.75):
        """Maximal marginal relevance: drop near-duplicate chunks."""
        chosen = []
        while cand and len(chosen) < k:
            best = max(cand, key=lambda i: lam * dense[i] - (1 - lam) *
                       (max(float(self.vecs[i] @ self.vecs[j]) for j in chosen) if chosen else 0))
            chosen.append(best)
            cand.remove(best)
        return [(self.chunks[i], float(dense[i])) for i in chosen]

    # ---- persistence
    def save(self, d):
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "vecs.npy"), self.vecs)
        with open(os.path.join(d, "chunks.json"), "w") as f:
            json.dump({"embedder": self.emb.name,
                       "chunks": [c.__dict__ for c in self.chunks]}, f)

    def load(self, d):
        with open(os.path.join(d, "chunks.json")) as f:
            data = json.load(f)
        if data["embedder"] != self.emb.name:
            raise RuntimeError(f"Index built with '{data['embedder']}', current embedder is "
                               f"'{self.emb.name}'. Re-ingest or use the same embedder.")
        self.chunks = [Chunk(**c) for c in data["chunks"]]
        self.vecs = np.load(os.path.join(d, "vecs.npy"))
        self._dirty = True
