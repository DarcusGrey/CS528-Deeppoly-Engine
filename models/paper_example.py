"""
POPL '19 Paper Running Example (Figure 2 & Figure 3):
4-layer fully connected feedforward network with ReLU activations.
"""

import numpy as np
from typing import Dict, Any


def get_paper_example_network() -> Dict[str, Any]:
    """
    Returns the exact weights, biases, input bounds, and expected intermediate
    values for the 12-variable network from the POPL 2019 DeepPoly paper.
    """
    # Layer 1: affine transform from [x1, x2] to [x3, x4]
    # x3 = 1*x1 + 1*x2 + 0
    # x4 = 1*x1 - 1*x2 + 0
    W1 = np.array([
        [1.0,  1.0],
        [1.0, -1.0]
    ], dtype=np.float64)
    b1 = np.array([0.0, 0.0], dtype=np.float64)

    # Layer 2: affine transform from [x5, x6] to [x7, x8]
    # x7 = 1*x5 + 1*x6 + 0
    # x8 = 1*x5 - 1*x6 + 0
    W2 = np.array([
        [1.0,  1.0],
        [1.0, -1.0]
    ], dtype=np.float64)
    b2 = np.array([0.0, 0.0], dtype=np.float64)

    # Layer 3: affine transform from [x9, x10] to [x11, x12]
    # x11 = 1*x9 + 1*x10 + 1
    # x12 = 0*x9 + 1*x10 + 0
    W3 = np.array([
        [1.0, 1.0],
        [0.0, 1.0]
    ], dtype=np.float64)
    b3 = np.array([1.0, 0.0], dtype=np.float64)

    # Input perturbation region: [-1, 1] for both pixels
    input_lower = np.array([-1.0, -1.0], dtype=np.float64)
    input_upper = np.array([ 1.0,  1.0], dtype=np.float64)

    # Expected exact numerical bounds from Figure 3 and Section 2:
    expected_bounds = {
        "x1": (-1.0, 1.0),
        "x2": (-1.0, 1.0),
        "x3": (-2.0, 2.0),
        "x4": (-2.0, 2.0),
        "x5": (0.0, 2.0),
        "x6": (0.0, 2.0),
        "x7": (0.0, 3.0),
        "x8": (-2.0, 2.0),
        "x9": (0.0, 3.0),
        "x10": (0.0, 2.0),
        "x11": (1.0, 5.5),
        "x12": (0.0, 2.0),
        "x13": (1.0, 4.0)   # x13 = x11 - x12 (Lower bound 1.0 proves robustness!)
    }

    return {
        "weights": [W1, W2, W3],
        "biases": [b1, b2, b3],
        "input_lower": input_lower,
        "input_upper": input_upper,
        "expected_bounds": expected_bounds
    }
