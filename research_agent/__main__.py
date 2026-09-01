"""Entry point for ``python -m research_agent``."""

import asyncio

from .cli import main

if __name__ == "__main__":
    asyncio.run(main())
