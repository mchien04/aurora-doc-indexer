"""Cross-platform Docker entrypoint supporting flexible grader CLI invocations.

Handles all of:
  - `docker run -e API_KEY=... <image>`
  - `docker run -e API_KEY=... <image> main.py`
  - `docker run -e API_KEY=... <image> --scrape-only`
  - `docker run -e API_KEY=... <image> python main.py`
"""
from __future__ import annotations

import os
import sys


def main() -> None:
    args = sys.argv[1:]
    if not args:
        os.execvp(sys.executable, [sys.executable, "main.py"])
    elif args[0].endswith(".py") or args[0].startswith("-"):
        os.execvp(sys.executable, [sys.executable, *args])
    else:
        os.execvp(args[0], args)


if __name__ == "__main__":
    main()
