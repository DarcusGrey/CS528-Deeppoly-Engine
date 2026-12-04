"""
MNIST Certification Test:
Runs DeepPoly on mnist_relu_3_50.onnx with sample test digits.
"""

import numpy as np
from deeppoly_engine import DeepPolyVerifier, IBPVerifier
from models.mnist_model import load_mnist_network, load_mnist_samples


def test_mnist_sample_zero_perturbation():
    weights, biases = load_mnist_network()
    samples = load_mnist_samples(num_samples=3)

    sample = samples[0]  # Digit 7
    img = sample["pixels"]
    label = sample["label"]

    # When epsilon = 0.0, the lower and upper bounds equal the clean image
    report = DeepPolyVerifier.verify_feedforward(
        weights_list=weights,
        biases_list=biases,
        input_lower=img,
        input_upper=img,
        target_class=label,
        activation="relu",
        record_traces=False
    )

    print(f"\nSample 0 (Digit {label}):")
    print(f"Clean logits: {np.round(report.clean_logits, 2)}")
    print(f"Predicted class: {report.predicted_class}")
    print(f"Is robust at epsilon=0.0: {report.is_robust}")
    assert report.predicted_class == label
    assert report.is_robust is True


def test_mnist_sample_small_epsilon():
    weights, biases = load_mnist_network()
    samples = load_mnist_samples(num_samples=3)

    sample = samples[0]  # Digit 7
    img = sample["pixels"]
    label = sample["label"]
    eps = 0.02

    input_low = np.clip(img - eps, 0.0, 1.0)
    input_high = np.clip(img + eps, 0.0, 1.0)

    # 1. DeepPoly Verification
    dp_report = DeepPolyVerifier.verify_feedforward(
        weights_list=weights,
        biases_list=biases,
        input_lower=input_low,
        input_upper=input_high,
        target_class=label,
        activation="relu",
        record_traces=False
    )

    # 2. IBP Baseline Verification
    ibp_report = IBPVerifier.verify_feedforward(
        weights_list=weights,
        biases_list=biases,
        input_lower=input_low,
        input_upper=input_high,
        target_class=label,
        activation="relu"
    )

    print(f"\n--- Digit {label} at epsilon = {eps} ---")
    print(f"DeepPoly Minimum Margin: {dp_report.min_margin:.4f} -> Robust: {dp_report.is_robust}")
    print(f"IBP Minimum Margin:      {ibp_report.min_margin:.4f} -> Robust: {ibp_report.is_robust}")
    print(f"Neuron Statistics: Active={dp_report.active_neurons}, Inactive={dp_report.inactive_neurons}, Crossing={dp_report.crossing_neurons}")

    # DeepPoly margin should strictly dominate IBP margin!
    assert dp_report.min_margin >= ibp_report.min_margin, "DeepPoly must be at least as tight as IBP"


if __name__ == "__main__":
    test_mnist_sample_zero_perturbation()
    test_mnist_sample_small_epsilon()
