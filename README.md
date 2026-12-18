# Document Q&A: RAG web app

## Run (Windows / Mac / Linux)
    pip install -r requirements.txt
    python server.py          # opens http://127.0.0.1:8000

Set your API key either in the sidebar (kept in server memory only) or before launching:
    Windows CMD:  set ANTHROPIC_API_KEY=your-key
    PowerShell:   $env:ANTHROPIC_API_KEY="your-key"
    Mac/Linux:    export ANTHROPIC_API_KEY=your-key

## Features
- Drag-and-drop upload: PDF, DOCX, PPTX, XLSX, CSV, HTML, JSON, Markdown, code, text
- Streaming answers with clickable [n] citations that open the exact source passage
- Tick/untick documents to limit what a question searches
- Follow-up questions understood; "Clear chat" resets memory
- Index persists in `rag_index/`; uploads stored in `uploads/`

CLI still works: `python cli.py chat`
Environment: RAG_MODEL (default claude-sonnet-5-5), RAG_EMBEDDER (auto | hash), PORT (default 8000)

## Free local model
    ollama pull llama3.2
    python free_server.py
