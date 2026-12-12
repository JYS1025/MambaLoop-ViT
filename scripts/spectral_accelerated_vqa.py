#!/usr/bin/env python3
"""Run the frozen spectral CLI with an independently validated execution plan."""

import argparse
import sys
from pathlib import Path

from spectral_execution_runtime import install_worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-plan", type=Path, required=True)
    args, remaining = parser.parse_known_args()
    cli = install_worker(args.execution_plan)
    sys.argv = [sys.argv[0], *remaining]
    cli.main()


if __name__ == "__main__":
    main()
