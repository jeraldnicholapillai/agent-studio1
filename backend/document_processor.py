"""
Lightweight document parsing & text chunking.
Supports PDF, DOCX, PPTX and TXT files.
"""
from pypdf import PdfReader
from docx import Document as DocxDocument
from pptx import Presentation


def extract_text(file_path: str, file_type: str) -> list[dict]:
    """
    Returns a list of {"text": str, "page": int} blocks so we can keep
    page/slide numbers for citations.
    """
    file_type = file_type.lower()
    if file_type == "pdf":
        return _extract_pdf(file_path)
    if file_type == "docx":
        return _extract_docx(file_path)
    if file_type == "pptx":
        return _extract_pptx(file_path)
    if file_type == "txt":
        return _extract_txt(file_path)
    raise ValueError(f"Unsupported file type: {file_type}")


def _extract_pdf(file_path: str) -> list[dict]:
    reader = PdfReader(file_path)
    blocks = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            blocks.append({"text": text, "page": i})
    return blocks


def _extract_docx(file_path: str) -> list[dict]:
    doc = DocxDocument(file_path)
    full_text = []
    for para in doc.paragraphs:
        if para.text.strip():
            full_text.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                full_text.append(" | ".join(cells))
    text = "\n".join(full_text)
    return [{"text": text, "page": 1}] if text.strip() else []


def _extract_pptx(file_path: str) -> list[dict]:
    prs = Presentation(file_path)
    blocks = []
    for i, slide in enumerate(prs.slides, start=1):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    run_text = "".join(run.text for run in para.runs)
                    if run_text.strip():
                        texts.append(run_text)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells]
                    if any(cells):
                        texts.append(" | ".join(cells))
        text = "\n".join(texts)
        if text.strip():
            blocks.append({"text": text, "page": i})
    return blocks


def _extract_txt(file_path: str) -> list[dict]:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    return [{"text": text, "page": 1}] if text.strip() else []


def chunk_text(blocks: list[dict], chunk_size: int = 1000, chunk_overlap: int = 150) -> list[dict]:
    """
    Simple sliding-window chunker over characters, preserving the source
    page/slide number for each chunk so citations can point back to it.
    """
    chunks = []
    for block in blocks:
        text = block["text"]
        page = block["page"]
        if len(text) <= chunk_size:
            if text.strip():
                chunks.append({"text": text.strip(), "page": page})
            continue

        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk = text[start:end].strip()
            if chunk:
                chunks.append({"text": chunk, "page": page})
            if end == len(text):
                break
            start = end - chunk_overlap
            if start < 0:
                start = 0
    return chunks
