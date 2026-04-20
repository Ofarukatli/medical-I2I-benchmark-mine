"""Compatibility entry point for conditional noise-start flow matching.

Prefer:

    python scripts/flow_matching.py train --task-name PD_T2 --start-mode noise
"""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from t1t2converter.flow_cli import main


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] not in {"train", "validate", "infer"}:
        args = ["train", "--start-mode", "noise", *args]
    main(argv=args)
