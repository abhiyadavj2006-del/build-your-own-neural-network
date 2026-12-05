"""Quickstart example -- the one-command demo, as an example script.

Run:  python3 examples/quickstart_example.py
  (or: python3 quickstart.py -- same demo, from the repository root)

Trains XOR (4/4), a small CNN on 200 MNIST images, and a tiny GPT
for 30 steps, then prints what each one learned. See quickstart.py
for the implementation.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import quickstart  # noqa: E402


def main():
    return quickstart.main()


if __name__ == "__main__":
    sys.exit(main())
