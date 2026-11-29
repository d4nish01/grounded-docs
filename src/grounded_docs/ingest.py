"""Load .txt / .md / .pdf files into plain text."""
from __future__ import annotations

from pathlib import Path

SUPPORTED = {".txt", ".md", ".markdown", ".pdf"}


def load_file(path: str | Path) -> str:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        return p.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF support needs the 'pypdf' package: pip install pypdf") from exc
        reader = PdfReader(str(p))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    raise ValueError(f"unsupported file type: {suffix or p.name}")


def iter_documents(path: str | Path) -> list[tuple[str, str, str]]:
    """Yield (source, title, text) for a file or every supported file under a directory."""
    p = Path(path)
    files = [p] if p.is_file() else sorted(
        f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED
    )
    docs = []
    for f in files:
        text = load_file(f)
        if text.strip():
            docs.append((str(f), f.stem, text))
    return docs
