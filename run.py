#!/usr/bin/env python3
"""
DocFusion pipeline entry point.

  python run.py train --train-dir dummy_data/train --work-dir work/pipeline
  python run.py predict --model-dir work/pipeline/extraction_model --data-dir dummy_data/test --output work/predictions.jsonl
"""

import sys
import warnings
from pathlib import Path

from dateutil.parser import UnknownTimezoneWarning

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

# Suppress noisy timezone warnings from dateutil during parsing
warnings.filterwarnings("ignore", category=UnknownTimezoneWarning)

from docfusion.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
