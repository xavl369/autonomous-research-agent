"""Entry point for ``python -m research_agent``."""

import asyncio
import sys

from .cli import main

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped. Whatever the run had saved is still in its folder.")
        sys.exit(130)
