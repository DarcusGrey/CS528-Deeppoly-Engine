"""
DeepPoly Verification CLI Runner:
Demonstration tool for certifying neural networks via the DeepPoly abstract domain.
"""

import argparse
import sys
import numpy as np

from deeppoly_engine import (
    DeepPolyVerifier,
    IBPVerifier,
    TracePartitioningVerifier
)
from models.paper_example import get_paper_example_network
from models.mnist_model import load_mnist_network, load_mnist_samples


def run_paper_demo(epsilon: float = 0.0):
    print("=" * 70)
    print("DEEPPOLY CERTIFICATION: POPL 2019 PAPER RUNNING EXAMPLE (Figures 2 & 3)")
    print("=" * 70)
    model = get_paper_example_network()
    
    if epsilon > 0:
        model["input_lower"] = np.array([-1.0 - epsilon, -1.0 - epsilon])
        model["input_upper"] = np.array([ 1.0 + epsilon,  1.0 + epsilon])

    report = DeepPolyVerifier.verify_feedforward(
        weights_list=model["weights"],
        biases_list=model["biases"],
        input_lower=model["input_lower"],
        input_upper=model["input_upper"],
        target_class=0,
        activation="relu",
        record_traces=True
    )

    domain = report.domain
    var_names = domain.get_var_names()

    print(f"\nInput Region: [{model['input_lower'][0]:.2f}, {model['input_upper'][0]:.2f}]^2")
    print("\nLayer-by-Layer Variables:")
    print(f"{'Variable':<8} {'Layer':<10} {'Regime':<16} {'Concrete Interval':<22} {'Width':<8}")
    print("-" * 70)
    for i, n in enumerate(domain.neurons):
        sym = n.get_symbolic_strings(var_names)
        print(f"x{i+1:<7} Layer {n.layer_idx:<4} {n.regime.value:<16} {sym['concrete']:<22} {n.concrete_bounds.width:<8.3f}")

    margin = report.margins[0]
    print("\n" + "=" * 70)
    print("SPECIFICATION & CERTIFICATION RESULT:")
    print(f"Objective: Prove x11 > x12 (Class 1 dominates Class 2)")
    print(f"Margin variable: x13 = x11 - x12")
    print(f"Certified Concrete Bounds: [{margin.concrete_lower:.4f}, {margin.concrete_upper:.4f}]")
    if report.is_robust:
        print(f"STATUS: [CERTIFIED ROBUST] -> Lower bound {margin.concrete_lower:.4f} > 0.0")
    else:
        print(f"STATUS: [UNVERIFIED] -> Lower bound {margin.concrete_lower:.4f} <= 0.0")
    print("=" * 70)


def run_mnist_demo(sample_idx: int = 0, epsilon: float = 0.02, compare_ibp: bool = True):
    print("=" * 70)
    print(f"DEEPPOLY CERTIFICATION: MNIST BENCHMARK (Digit Sample #{sample_idx}, Epsilon={epsilon})")
    print("=" * 70)
    weights, biases = load_mnist_network()
    samples = load_mnist_samples(num_samples=max(10, sample_idx + 1))

    if sample_idx >= len(samples):
        print(f"Error: Sample #{sample_idx} not found.")
        return

    sample = samples[sample_idx]
    img = sample["pixels"]
    if img.ndim == 1:
        img = img.reshape(28, 28)
    label = sample["label"]

    low_px = np.clip(img - epsilon, 0.0, 1.0).flatten()
    high_px = np.clip(img + epsilon, 0.0, 1.0).flatten()

    # 1. DeepPoly Verification
    dp_report = DeepPolyVerifier.verify_feedforward(
        weights_list=weights,
        biases_list=biases,
        input_lower=low_px,
        input_upper=high_px,
        target_class=label,
        activation="relu",
        record_traces=False
    )

    print(f"\nTrue Class Label: Digit {label}")
    print(f"Clean Prediction: Digit {dp_report.predicted_class} (Logit: {dp_report.clean_logits[label]:.2f})")
    print(f"DeepPoly Minimum Certified Margin: {dp_report.min_margin:.4f}")
    print(f"DeepPoly Verification Status: {'[CERTIFIED ROBUST]' if dp_report.is_robust else '[UNVERIFIED]'}")
    print(f"Neuron Activation States: Active={dp_report.active_neurons}, Inactive={dp_report.inactive_neurons}, Crossing={dp_report.crossing_neurons}")

    if compare_ibp:
        ibp_report = IBPVerifier.verify_feedforward(
            weights_list=weights,
            biases_list=biases,
            input_lower=low_px,
            input_upper=high_px,
            target_class=label,
            activation="relu"
        )
        print("\n" + "-" * 70)
        print("COMPARATIVE EVALUATION: DEEPPOLY VS. INTERVAL BOUND PROPAGATION (IBP)")
        print(f"{'Competitor':<12} {'DeepPoly Margin Lower':<24} {'IBP Margin Lower':<20} {'Advantage'}")
        print("-" * 70)
        for idx in range(len(dp_report.margins)):
            m_dp = dp_report.margins[idx]
            m_ibp = ibp_report.margins[idx]
            c = m_dp.competitor_class
            dp_val = m_dp.concrete_lower
            ibp_val = m_ibp[1]
            diff = dp_val - ibp_val
            print(f"vs Digit {c:<4} {dp_val:<24.4f} {ibp_val:<20.4f} +{diff:.4f}")
        print("-" * 70)
        print(f"IBP Minimum Margin:      {ibp_report.min_margin:.4f} -> {'[ROBUST]' if ibp_report.is_robust else '[FAILED]'}")
        print(f"DeepPoly Minimum Margin: {dp_report.min_margin:.4f} -> {'[ROBUST]' if dp_report.is_robust else '[FAILED]'}")
    print("=" * 70)


def run_rotation_demo(sample_idx: int = 0, angle: float = 5.0, num_batches: int = 3, epsilon: float = 0.0):
    print("=" * 70)
    print(f"DEEPPOLY ROTATION CERTIFICATION: TRACE PARTITIONING (Angle +/-{angle} deg, Batches={num_batches})")
    print("=" * 70)
    weights, biases = load_mnist_network()
    samples = load_mnist_samples(num_samples=max(10, sample_idx + 1))
    sample = samples[sample_idx]
    img = sample["pixels"]
    if img.ndim == 1:
        img = img.reshape(28, 28)
    label = sample["label"]

    report = TracePartitioningVerifier.verify_rotation(
        image=img,
        weights_list=weights,
        biases_list=biases,
        alpha_deg=-angle,
        beta_deg=angle,
        num_batches=num_batches,
        sub_samples_per_batch=10,
        epsilon=epsilon,
        target_class=label
    )

    print(f"Target Label: Digit {label}")
    print(f"Rotation Range: [-{angle:.1f} deg, +{angle:.1f} deg] divided into {num_batches} batches")
    print("-" * 70)
    for b in report.batch_results:
        status_str = "[CERTIFIED]" if b.is_verified else "[UNVERIFIED]"
        print(f"Batch #{b.batch_idx}: [{b.alpha_batch:+.2f} deg, {b.beta_batch:+.2f} deg] -> Min Margin = {b.min_margin:+.4f} {status_str}")
    print("-" * 70)
    print(f"Overall Rotation Robustness: {'[CERTIFIED ROBUST]' if report.is_verified else '[UNVERIFIED]'}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="DeepPoly Neural Network Certification CLI")
    parser.add_argument("--model", type=str, default="paper", choices=["paper", "mnist", "rotate"], help="Model or mode to verify")
    parser.add_argument("--epsilon", type=float, default=0.02, help="L_inf perturbation budget epsilon")
    parser.add_argument("--sample", type=int, default=0, help="MNIST sample index (0-9)")
    parser.add_argument("--angle", type=float, default=5.0, help="Rotation angle in degrees (+/-)")
    parser.add_argument("--batches", type=int, default=3, help="Number of trace partitioning batches")
    parser.add_argument("--no_ibp", action="store_true", help="Disable IBP comparative evaluation")

    args = parser.parse_args()

    if args.model == "paper":
        run_paper_demo(epsilon=args.epsilon if args.epsilon != 0.02 else 0.0)
    elif args.model == "rotate":
        run_rotation_demo(sample_idx=args.sample, angle=args.angle, num_batches=args.batches, epsilon=0.0)
    else:
        run_mnist_demo(sample_idx=args.sample, epsilon=args.epsilon, compare_ibp=not args.no_ibp)


if __name__ == "__main__":
    main()
