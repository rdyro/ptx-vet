"""CLI entrypoint for `python -m ptx_vet`."""

from __future__ import annotations

import subprocess
import sys

from . import find_binary


def main() -> int:
  return subprocess.call([str(find_binary()), *sys.argv[1:]])


if __name__ == "__main__":
  raise SystemExit(main())
