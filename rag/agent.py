"""The RAG agent: ingest -> retrieve -> grounded, cited answer."""
import os
from .chunker import Chunk, chunk_text
from .embeddings import get_embedder
from .loaders import load_document
from .store import VectorStore

MODEL = os.environ.get("RAG_MODEL", "claude-sonnet-5-5")

SYSTEM = """You are a document analyst. Answer the user's question using ONLY the numbered \
context excerpts provided. Rules:
- Cite every factual claim with its excerpt number in square brackets, e.g. [2] or [1][3].
- If the excerpts do not contain the answer, say so plainly and mention what related \
information you did find. Never invent facts.
- If excerpts conflict, point out the conflict and cite both.
- For tables/spreadsheet rows (cells separated by |), read them carefully and compute \
when asked, showing the numbers used.
- Be concise and direct. Use the same language as the question."""

CONDENSE = """Given the chat history and a follow-up question, rewrite the follow-up as a \
standalone search query that makes sense without the history. Output only the query."""


class RAGAgent:
    def __init__(self, index_dir="rag_index", embedder="auto", chunk_size=900, overlap=150, top_k=6):
        self.dir, self.chunk_size, self.overlap, self.top_k = index_dir, chunk_size, overlap, top_k
        self.store = VectorStore(get_embedder(embedder))
        self.history = []
        self._client = None
        if os.path.exists(os.path.join(index_dir, "chunks.json")):
            self.store.load(index_dir)

    # ---------- LLM
    @property
    def client(self):
        if self._client is None and os.environ.get("ANTHROPIC_API_KEY"):
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def _llm(self, system, messages, max_tokens=1200, stream=False):
        if stream:
            with self.client.messages.stream(model=MODEL, max_tokens=max_tokens,
                                             system=system, messages=messages) as s:
                for t in s.text_stream:
                    yield t
        else:
            r = self.client.messages.create(model=MODEL, max_tokens=max_tokens,
                                            system=system, messages=messages)
            yield "".join(b.text for b in r.content if b.type == "text")

    # ---------- ingestion
    def ingest(self, paths):
        files = []
        for p in paths:
            if os.path.isdir(p):
                for root, _, fs in os.walk(p):
                    files += [os.path.join(root, f) for f in fs if not f.startswith(".")]
            else:
                files.append(p)
        report = []
        for path in files:
            name = os.path.basename(path)
            try:
                pages = load_document(path)
            except Exception as e:
                report.append((name, 0, f"skipped: {e}"))
                continue
            chunks = [Chunk(t, name, pg.loc) for pg in pages
                      for t in chunk_text(pg.text, self.chunk_size, self.overlap)]
            if not chunks:
                report.append((name, 0, "skipped: no extractable text (scanned? try OCR)"))
                continue
            self.store.remove_source(name)  # re-ingest replaces old version
            self.store.add(chunks)
            report.append((name, len(chunks), "ok"))
        self.store.save(self.dir)
        return report

    # ---------- querying
    def _standalone(self, question, history):
        if not history or not self.client:
            return question
        hist = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history[-6:])
        msg = f"History:\n{hist}\n\nFollow-up: {question}"
        try:
            return next(self._llm(CONDENSE, [{"role": "user", "content": msg}], 150)).strip() or question
        except Exception:
            return question

    def retrieve(self, question, sources=None, history=None):
        q = self._standalone(question, history if history is not None else self.history)
        return self.store.search(q, self.top_k, sources)

    @staticmethod
    def _context(hits):
        return "\n\n".join(
            f"[{i}] (source: {c.source}{', ' + c.loc if c.loc else ''})\n{c.text}"
            for i, (c, _) in enumerate(hits, 1))

    def generate(self, question, hits, history=None, stream=True):
        """Yield the answer text for already-retrieved hits."""
        history = self.history if history is None else history
        if not hits:
            yield "I couldn't find anything relevant in the indexed documents."
            return
        if not self.client:  # offline fallback: show best passages
            yield "No API key configured, so here are the most relevant passages:\n\n"
            for i, (c, s) in enumerate(hits[:3], 1):
                yield f"[{i}] {c.source} {c.loc}\n{c.text[:600]}\n\n"
            return
        user = f"Context excerpts:\n\n{self._context(hits)}\n\nQuestion: {question}"
        msgs = history[-6:] + [{"role": "user", "content": user}]
        yield from self._llm(SYSTEM, msgs, stream=stream)

    def ask(self, question, sources=None, stream=True):
        """CLI helper. Yields answer pieces; self.last_hits holds the citations."""
        if not self.store.chunks:
            yield "No documents indexed yet. Ingest some first."
            return
        hits = self.last_hits = self.retrieve(question, sources)
        out = []
        for piece in self.generate(question, hits, stream=stream):
            out.append(piece)
            yield piece
        if self.client:
            self.history += [{"role": "user", "content": question},
                             {"role": "assistant", "content": "".join(out)}]

    def answer(self, question, sources=None):
        return "".join(self.ask(question, sources))
