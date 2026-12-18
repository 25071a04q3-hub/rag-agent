"""Web server for the RAG agent.   Run:  python server.py   then open http://127.0.0.1:8000"""
import json, os, threading, webbrowser
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
import uvicorn
from rag import RAGAgent

ROOT = Path(__file__).parent
UPLOADS = ROOT / "uploads"
UPLOADS.mkdir(exist_ok=True)

agent = RAGAgent(index_dir=str(ROOT / "rag_index"), embedder=os.environ.get("RAG_EMBEDDER", "auto"))
lock = threading.RLock()
sessions: dict[str, list] = {}
app = FastAPI(title="RAG Agent")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/status")
def status():
    return {"has_key": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "embedder": agent.store.emb.name, "model": os.environ.get("RAG_MODEL", "claude-sonnet-5-5")}


class KeyIn(BaseModel):
    key: str


@app.post("/api/key")
def set_key(body: KeyIn):
    """Kept in server memory only (never written to disk)."""
    os.environ["ANTHROPIC_API_KEY"] = body.key.strip()
    agent._client = None
    return {"has_key": bool(body.key.strip())}


def _docs():
    counts = {}
    for c in agent.store.chunks:
        counts[c.source] = counts.get(c.source, 0) + 1
    return [{"name": n, "chunks": k} for n, k in sorted(counts.items())]


@app.get("/api/docs")
def list_docs():
    with lock:
        return _docs()


@app.post("/api/upload")
def upload(files: list[UploadFile] = File(...)):
    results = []
    for f in files:
        name = os.path.basename(f.filename or "file")
        path = UPLOADS / name
        path.write_bytes(f.file.read())
        with lock:
            results += [{"name": n, "chunks": k, "status": s} for n, k, s in agent.ingest([str(path)])]
    with lock:
        return {"results": results, "docs": _docs()}


@app.delete("/api/docs/{name}")
def delete_doc(name: str):
    with lock:
        if name not in agent.store.sources():
            raise HTTPException(404, "Document not found")
        agent.store.remove_source(name)
        agent.store.save(agent.dir)
    (UPLOADS / os.path.basename(name)).unlink(missing_ok=True)
    return {"docs": _docs()}


class ChatIn(BaseModel):
    question: str
    session: str = "default"
    sources: list[str] | None = None


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/api/chat")
def chat(body: ChatIn):
    history = sessions.setdefault(body.session, [])

    def stream():
        try:
            if not agent.store.chunks:
                yield sse("token", "Upload a document first, then ask me about it.")
                yield sse("done", {})
                return
            with lock:
                hits = agent.retrieve(body.question, body.sources or None, history)
            yield sse("sources", [{"n": i, "source": c.source, "loc": c.loc,
                                   "text": c.text, "score": round(s, 3)}
                                  for i, (c, s) in enumerate(hits, 1)])
            out = []
            for piece in agent.generate(body.question, hits, history):
                out.append(piece)
                yield sse("token", piece)
            if agent.client:
                history.extend([{"role": "user", "content": body.question},
                                {"role": "assistant", "content": "".join(out)}])
        except Exception as e:
            msg = str(e)
            if "credit balance" in msg:
                msg = "Your Anthropic API credit balance is too low. Add credits at platform.claude.com."
            elif "authentication" in msg.lower() or "api_key" in msg.lower():
                msg = "The API key is missing or invalid. Set it in the sidebar."
            yield sse("error", msg)
        yield sse("done", {})

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/reset/{session}")
def reset(session: str):
    sessions.pop(session, None)
    return {"ok": True}


if __name__ == "__main__":
    host, port = "127.0.0.1", int(os.environ.get("PORT", 8000))
    threading.Timer(1.5, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
