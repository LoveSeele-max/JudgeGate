"""Run one timed Dev batch through the normal CLI.

This archived entry point keeps the old measurement workflow discoverable. The
timing file is produced by ``scripts/run_batch.py --timings-output`` so the
normal batch path remains the only execution implementation.
"""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_batch import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
