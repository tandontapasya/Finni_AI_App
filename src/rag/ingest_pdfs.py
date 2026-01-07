import json
from pathlib import Path
from typing import Dict, List

from pypdf import PdfReader

from src.core.config import CONFIG
import json
from pathlib import Path
from typing import Dict, List

from pypdf import PdfReader

from src.core.config import CONFIG
from src.core.logger import logger
from src.rag.ingest import ingest_from_json


def extract_text_from_pdf(path: Path) -> str:
    try:
        reader = PdfReader(str(path))
        pages = []
        for p in reader.pages:
            try:
                text = p.extract_text() or ""
            except Exception:
                text = ""
            pages.append(text)
        return "\n\n".join(pages)
    except Exception as e:
        logger.exception("Failed to read PDF %s: %s", path, e)
        return ""


def classify_section(text: str, filename: str, mapping: Dict[str, List[str]]) -> str:
    name = filename.lower()
    # Prefer filename matches first
    for section, keywords in mapping.items():
        for k in keywords:
            if k and k in name:
                return section
    # Then search content
    lower = text.lower()
    for section, keywords in mapping.items():
        for k in keywords:
            if k and k in lower:
                return section
    return "misc"


def segregate_and_ingest(all_input_dirs: List[str] = None):
    cfg = CONFIG.get("pdfs", {})
    input_dirs = all_input_dirs or cfg.get("input_dirs", ["src/data", "data"])
    mapping = cfg.get("section_keywords", {}) or {}

    found = []
    for d in input_dirs:
        p = Path(d)
        if not p.exists():
            continue
        for f in p.rglob("*.pdf"):
            found.append(f)

    if not found:
        logger.info("No PDFs found in configured input dirs: %s", input_dirs)
        return

    per_section: Dict[str, List[Dict]] = {}

    for pdf in found:
        logger.info("Processing PDF: %s", pdf)
        text = extract_text_from_pdf(pdf)
        section = classify_section(text, pdf.name, mapping)
        logger.info("Classified '%s' as section '%s'", pdf.name, section)
        per_section.setdefault(section, []).append({
            "text": text,
            "meta": {"source": str(pdf), "filename": pdf.name, "section": section}
        })

    # For each section, write a jsonl and call existing JSONL ingestion
    for section, items in per_section.items():
        persist_path = f"src/data/faiss_{section}"
        persist_dir = Path(persist_path)
        persist_dir.mkdir(parents=True, exist_ok=True)

        jsonl_path = persist_dir / "docs.jsonl"
        logger.info("Writing %d docs to %s", len(items), jsonl_path)
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")

        # call existing ingest pipeline
        try:
            ingest_from_json(str(jsonl_path), str(persist_path))
        except Exception:
            logger.exception("Failed to ingest JSONL for section %s", section)

    logger.info("PDF ingestion complete. Built FAISS indexes for sections: %s", list(per_section.keys()))
