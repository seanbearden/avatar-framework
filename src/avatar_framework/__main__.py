"""python -m avatar_framework: the same as the avatar-scout command."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
