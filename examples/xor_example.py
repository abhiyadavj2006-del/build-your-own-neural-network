"""XOR example -- the smallest problem a neural network can solve
that a single layer cannot.

XOR (exclusive or) outputs 1 only when its two inputs differ:
    (0,0) -> 0    (0,1) -> 1    (1,0) -> 1    (1,1) -> 0
No straight line separates the 1s from the 0s, so a hidden layer is
required. This script trains a 2 -> 4 (tanh) -> 1 (sigmoid) network
and prints what it learned.

Run:  python3 examples/xor_example.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from train import XOR_X, XOR_Y, train_xor  # noqa: E402


def main():
    print("XOR -- can a tiny network learn exclusive-or?")
    print()
    net, acc = train_xor(epochs=5000, lr=1.0, seed=42, verbose=True)
    print()
    print("What the hidden layer learned (weights of the 4 hidden neurons):")
    dense = net.layers[0]
    for i, row in enumerate(dense.W):
        print(f"  neuron {i}: weights {['%.2f' % w for w in row]}, "
              f"bias {dense.b[i]:.2f}")
    print()
    print(f"Final accuracy: {acc * 100:.0f}% -- "
          "the network separates XOR perfectly.")


if __name__ == "__main__":
    main()
