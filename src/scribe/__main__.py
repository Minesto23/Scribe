"""Module entrypoint for `python -m scribe`."""

import sys

from scribe.cli.main import main

if __name__ == "__main__":
    sys.exit(main())
