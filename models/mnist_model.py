"""
MNIST Model & Dataset Loader:
Extracts weights from mnist_relu_3_50.onnx and parses test images from mnist_test.csv.
"""

import os
from typing import Dict, Any, List, Tuple
import numpy as np
import onnx
from onnx import numpy_helper


def load_mnist_network(onnx_path: str = "models/mnist_relu_3_50.onnx") -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Extracts weight and bias matrices from the 3-layer FC ReLU ONNX model.
    Layer 1: (50, 784), (50,)
    Layer 2: (50, 50), (50,)
    Layer 3: (10, 50), (10,)
    """
    if not os.path.isabs(onnx_path):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        onnx_path = os.path.join(base_dir, onnx_path)

    model = onnx.load(onnx_path)
    weights_dict = {}
    for init in model.graph.initializer:
        weights_dict[init.name] = numpy_helper.to_array(init)

    # In mnist_relu_3_50.onnx:
    # 2.weight, 2.bias -> Layer 1
    # 4.weight, 4.bias -> Layer 2
    # 6.weight, 6.bias -> Layer 3
    W1 = weights_dict["2.weight"].astype(np.float64)
    b1 = weights_dict["2.bias"].astype(np.float64)

    W2 = weights_dict["4.weight"].astype(np.float64)
    b2 = weights_dict["4.bias"].astype(np.float64)

    W3 = weights_dict["6.weight"].astype(np.float64)
    b3 = weights_dict["6.bias"].astype(np.float64)

    return [W1, W2, W3], [b1, b2, b3]


def load_mnist_samples(
    csv_path: str = "data/mnist_test.csv",
    num_samples: int = 10
) -> List[Dict[str, Any]]:
    """
    Loads normalized [0, 1] test digit images and ground truth labels.
    """
    if not os.path.isabs(csv_path):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        csv_path = os.path.join(base_dir, csv_path)

    samples = []
    if not os.path.exists(csv_path):
        return samples

    with open(csv_path, "r") as f:
        for idx, line in enumerate(f):
            if idx >= num_samples:
                break
            parts = line.strip().split(",")
            label = int(parts[0])
            raw_pixels = np.array([float(p) for p in parts[1:]], dtype=np.float64)
            normalized_pixels = raw_pixels / 255.0
            image_2d = normalized_pixels.reshape(28, 28)

            samples.append({
                "sample_idx": idx,
                "label": label,
                "pixels": normalized_pixels,
                "image_2d": image_2d
            })

    return samples
