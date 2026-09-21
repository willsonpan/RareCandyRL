"""Allow ``python -m web`` as an alias for ``python -m web.server``."""

from .server import main

if __name__ == "__main__":
    main()
