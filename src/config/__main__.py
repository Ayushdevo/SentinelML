"""Module entrypoint for ``python -m src.config``."""

import sys

from src.config.cli import main

if __name__ == "__main__":
    sys.exit(main())
