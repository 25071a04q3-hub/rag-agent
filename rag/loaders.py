"""Turn any supported file into a list of (location, text) pages."""
import csv, json, os
from dataclasses import dataclass


@dataclass
class Page:
    text: str
    loc: str  # e.g. "p. 3", "slide 2", "sheet Sales", "" for flat text


TEXT_EXT = {".txt", ".md", ".rst", ".log", ".py", ".js", ".ts", ".java", ".c", ".cpp",
            ".go", ".rs", ".sql", ".yaml", ".yml", ".toml", ".ini", ".xml", ".tex"}


def _read_text(path):
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            with open(path, encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, UnicodeError):
            continue
    return ""


def _pdf(path):
    from pypdf import PdfReader
    reader = PdfReader(path)
    return [Page(p.extract_text() or "", f"p. {i}") for i, p in enumerate(reader.pages, 1)]


def _docx(path):
    import docx
    d = docx.Document(path)
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for t in d.tables:
        for row in t.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return [Page("\n".join(parts), "")]


def _pptx(path):
    from pptx import Presentation
    pages = []
    for i, slide in enumerate(Presentation(path).slides, 1):
        txt = []
        for sh in slide.shapes:
            if sh.has_text_frame:
                txt.append(sh.text_frame.text)
            if getattr(sh, "has_table", False) and sh.has_table:
                for row in sh.table.rows:
                    txt.append(" | ".join(c.text for c in row.cells))
        if slide.has_notes_slide:
            txt.append("Notes: " + slide.notes_slide.notes_text_frame.text)
        pages.append(Page("\n".join(txt), f"slide {i}"))
    return pages


def _xlsx(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    pages = []
    for ws in wb.worksheets:
        rows = [" | ".join("" if v is None else str(v) for v in r) for r in ws.iter_rows(values_only=True)]
        pages.append(Page("\n".join(rows), f"sheet {ws.title}"))
    return pages


def _csv(path):
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rows = [" | ".join(r) for r in csv.reader(f)]
    return [Page("\n".join(rows), "")]


def _html(path):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(_read_text(path), "html.parser")
    for t in soup(["script", "style", "noscript"]):
        t.decompose()
    return [Page(soup.get_text("\n"), "")]


def _json(path):
    try:
        return [Page(json.dumps(json.loads(_read_text(path)), indent=2), "")]
    except json.JSONDecodeError:
        return [Page(_read_text(path), "")]


LOADERS = {".pdf": _pdf, ".docx": _docx, ".pptx": _pptx, ".xlsx": _xlsx, ".xlsm": _xlsx,
           ".csv": _csv, ".tsv": _csv, ".html": _html, ".htm": _html, ".json": _json}


def load_document(path: str) -> list[Page]:
    ext = os.path.splitext(path)[1].lower()
    fn = LOADERS.get(ext)
    if fn:
        pages = fn(path)
    elif ext in TEXT_EXT or ext == "":
        pages = [Page(_read_text(path), "")]
    else:  # unknown type: try as text, reject binary
        txt = _read_text(path)
        if "\x00" in txt[:2000]:
            raise ValueError(f"Unsupported binary file type: {ext}")
        pages = [Page(txt, "")]
    return [p for p in pages if p.text.strip()]
