import json, os, runpy, urllib.request
from pathlib import Path
from rag import RAGAgent

MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
URL = "http://127.0.0.1:11434/api/chat"


def generate(self, question, hits, history):
    context = "\n\n".join(f"[{i}] {c.source}\n{c.text}" for i, (c, _) in enumerate(hits, 1))
    system = ("Answer using only these passages and cite them like [1]. "
              "If the answer is not there, say you don't know.\n\n" + context)
    messages = [{"role": "system", "content": system}, *history[-6:],
                {"role": "user", "content": question}]
    body = json.dumps({"model": MODEL, "messages": messages, "stream": True,
                       "options": {"num_ctx": 8192}}).encode()
    request = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})

    answer = ""
    with urllib.request.urlopen(request) as response:
        for line in response:
            piece = json.loads(line).get("message", {}).get("content", "")
            answer += piece
            yield piece

    history += [{"role": "user", "content": question},
                {"role": "assistant", "content": answer}]


RAGAgent.generate = generate
runpy.run_path(str(Path(__file__).parent / "server.py"), run_name="__main__")