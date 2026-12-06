"""
Entry point for ``python -m neuroqwen`` and for the frozen builds.

The import below is deliberately absolute. PyInstaller analyses this file as a
top-level script named ``__main__`` with no parent package, so a relative
``from .launcher import main`` raises ``ImportError: attempted relative import
with no known parent package`` the instant the frozen binary starts — before any
output, which on a windowed build looks like the app simply not launching.
An absolute import works in both contexts.
"""

from __future__ import annotations

import multiprocessing
import sys


def main() -> int:
    # Must run before anything spawns a worker. `tokenizers` and `huggingface_hub`
    # both do, and on Windows each child would otherwise re-execute this module
    # and fork the whole application.
    multiprocessing.freeze_support()

    from neuroqwen.launcher import main as launcher_main

    return launcher_main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
