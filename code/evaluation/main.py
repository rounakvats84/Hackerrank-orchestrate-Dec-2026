"""Entry point for `python3 code/evaluation/main.py` -> runs independent evaluator."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from evaluator.evaluate import main

if __name__ == "__main__":
    raise SystemExit(main())
