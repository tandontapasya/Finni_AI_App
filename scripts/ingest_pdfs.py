#!/usr/bin/env python3
"""CLI wrapper to segregate and ingest PDFs into per-section FAISS indexes.

Usage examples:
  # default configured dirs
  python scripts/ingest_pdfs.py

  # provide custom input directories
  python scripts/ingest_pdfs.py --input src/data data/pdfs

  # be verbose
  python scripts/ingest_pdfs.py --verbose
"""
import argparse
import logging
from pathlib import Path

from src.core.logger import logger
from src.rag.ingest_pdfs import segregate_and_ingest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", "-i", nargs="*", help="Input directories to scan for PDFs (overrides config)")
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    input_dirs = None
    if args.input:
        # convert to strings
        input_dirs = [str(Path(d)) for d in args.input]

    logger.info("Starting PDF segregation & ingestion. input_dirs=%s", input_dirs)
    segregate_and_ingest(all_input_dirs=input_dirs)
    logger.info("Done.")


if __name__ == "__main__":
    main()
