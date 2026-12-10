"""Allow ``python -m dsk`` as a shortcut for ``python -m dsk.cli``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
