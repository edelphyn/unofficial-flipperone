#!/usr/bin/env python3
"""Start the teacher server job (the command is defined once, in release_v01.TEACHER)."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_v01 as R  # noqa: E402

sys.exit(subprocess.run([str(R.ROOT / "scripts/jobctl.sh"), "start", "teacher", "--"] + R.TEACHER, cwd=R.ROOT).returncode)
