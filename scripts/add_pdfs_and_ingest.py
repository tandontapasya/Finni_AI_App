#!/usr/bin/env python3
"""Copy provided PDF files into the project's data directory and run ingestion.

This script does NOT fetch remote PDFs. Provide local file paths to PDF files you
own or have permission to ingest. After copying, it calls the existing
`segregate_and_ingest()` pipeline to classify and build FAISS indexes.

Usage:
  python scripts/add_pdfs_and_ingest.py /path/to/file1.pdf /path/to/file2.pdf
  python scripts/add_pdfs_and_ingest.py --dest data/pdfs *.pdf
"""
import argparse
from pathlib import Path
import shutil
import logging

from src.core.logger import logger
from src.rag.ingest_pdfs import segregate_and_ingest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", help="PDF files to add to the project")
    p.add_argument("--dest", "-d", default="data/pdfs", help="Destination directory inside repo to copy PDFs into")
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    dest_dir = Path(args.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)

    copied = []
    for f in args.files:
        src = Path(f)
        if not src.exists():
            logger.warning("File not found, skipping: %s", src)
            continue
        if src.suffix.lower() != ".pdf":
            logger.warning("Not a PDF, skipping: %s", src)
            continue
        dst = dest_dir / src.name
        shutil.copy2(str(src), str(dst))
        copied.append(dst)
        logger.info("Copied %s -> %s", src, dst)

    if not copied:
        logger.info("No files copied; nothing to ingest.")
        return

    # Call existing ingestion routine which scans configured input dirs
    logger.info("Running segregation & ingestion on configured input dirs...")
    segregate_and_ingest()
    logger.info("Done. FAISS indexes updated for any new PDFs.")


if __name__ == "__main__":
    main()
