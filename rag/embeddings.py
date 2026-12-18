"""Embedders. Uses sentence-transformers if installed, else a pure-numpy
hashing embedder (word + char n-grams) so the agent always works offline."""
import hashlib, re
import numpy as np


def _tok(s):
    return re.findall(r"\w+", s.lower())


class HashEmbedder:
    name = "hash-512"
    dim = 512

    def _vec(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        toks = _tok(text)
        feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
        for t in toks:  # char trigrams give typo / morphology robustness
            t = f"<{t}>"
            feats += [t[i:i + 3] for i in range(max(1, len(t) - 2))]
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest()[:8], 16)
            v[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(self, texts, is_query=False):
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class STEmbedder:
    def __init__(self, model="BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model)
        self.name = model
        self.dim = getattr(self.m, "get_embedding_dimension", self.m.get_sentence_embedding_dimension)()
        self.qprefix = "Represent this sentence for searching relevant passages: " if "bge" in model else ""

    def encode(self, texts, is_query=False):
        if is_query:
            texts = [self.qprefix + t for t in texts]
        return np.asarray(self.m.encode(texts, normalize_embeddings=True, batch_size=32,
                                        show_progress_bar=len(texts) > 64), dtype=np.float32)


def get_embedder(prefer="auto"):
    if prefer != "hash":
        try:
            return STEmbedder() if prefer in ("auto", "st") else STEmbedder(prefer)
        except Exception:
            if prefer not in ("auto",):
                raise
    return HashEmbedder()
