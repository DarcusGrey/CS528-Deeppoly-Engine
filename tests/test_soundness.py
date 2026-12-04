"""
Soundness Verification Tests:
Tests the fundamental invariant gamma_n(a) subseteq prod [l_i, u_i]
by sampling thousands of concrete points inside the adversarial region
and verifying that the true concrete values of every intermediate neuron
strictly fall within the certified concrete bounds.
"""

import pytest
import numpy as np
from deeppoly_engine import DeepPolyVerifier
from models.paper_example import get_paper_example_network


def test_paper_example_soundness_random_sampling():
    model = get_paper_example_network()
    report = DeepPolyVerifier.verify_feedforward(
        weights_list=model["weights"],
        biases_list=model["biases"],
        input_lower=model["input_lower"],
        input_upper=model["input_upper"],
        target_class=0,
        activation="relu"
    )

    np.random.seed(42)
    num_samples = 5000
    # Sample uniformly in [-1, 1]^2
    samples_x1 = np.random.uniform(-1.0, 1.0, num_samples)
    samples_x2 = np.random.uniform(-1.0, 1.0, num_samples)

    W1, W2, W3 = model["weights"]
    b1, b2, b3 = model["biases"]

    bounds = [n.concrete_bounds for n in report.domain.neurons]

    for k in range(num_samples):
        x1 = samples_x1[k]
        x2 = samples_x2[k]

        # Concrete forward pass
        # Layer 1
        x3 = 1.0 * x1 + 1.0 * x2
        x4 = 1.0 * x1 - 1.0 * x2
        x5 = max(0.0, x3)
        x6 = max(0.0, x4)

        # Layer 2
        x7 = 1.0 * x5 + 1.0 * x6
        x8 = 1.0 * x5 - 1.0 * x6
        x9 = max(0.0, x7)
        x10 = max(0.0, x8)

        # Layer 3
        x11 = 1.0 * x9 + 1.0 * x10 + 1.0
        x12 = 0.0 * x9 + 1.0 * x10 + 0.0

        x13 = x11 - x12

        concrete_vals = [x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12]

        for idx, val in enumerate(concrete_vals):
            intv = bounds[idx]
            assert intv.contains(val), (
                f"Soundness violation at x{idx+1}: concrete value {val:.6f} "
                f"not inside [{intv.lower:.6f}, {intv.upper:.6f}]"
            )

        # Margin soundness
        assert x13 >= report.margins[0].concrete_lower - 1e-9, (
            f"Margin lower bound violated: x13 = {x13:.6f} < {report.margins[0].concrete_lower:.6f}"
        )
        assert x13 <= report.margins[0].concrete_upper + 1e-9, (
            f"Margin upper bound violated: x13 = {x13:.6f} > {report.margins[0].concrete_upper:.6f}"
        )

    print(f"\n[SUCCESS] Soundness invariant verified over {num_samples} random concrete points!")


def test_relu_area_minimization_decision():
    """
    Verifies that the ReLU transformer chooses Candidate B when u <= -l
    and Candidate C when u > -l.
    """
    from deeppoly_engine.domain import DeepPolyDomain
    from deeppoly_engine.bounds import Interval
    from deeppoly_engine.transformers import ReLUTransformer

    # Case A: u = 2, l = -4 -> u <= -l (2 <= 4) -> Candidate B (y >= 0)
    domain_b = DeepPolyDomain(num_inputs=1, input_intervals=[Interval(-4.0, 2.0)])
    idx_b = ReLUTransformer.transform_neuron(domain_b, input_var_idx=0)
    neuron_b = domain_b.neurons[idx_b]
    assert "Candidate B" in neuron_b.chosen_candidate
    assert neuron_b.concrete_bounds.lower == 0.0
    assert neuron_b.concrete_bounds.upper == 2.0

    # Case B: u = 4, l = -2 -> u > -l (4 > 2) -> Candidate C (y >= x)
    domain_c = DeepPolyDomain(num_inputs=1, input_intervals=[Interval(-2.0, 4.0)])
    idx_c = ReLUTransformer.transform_neuron(domain_c, input_var_idx=0)
    neuron_c = domain_c.neurons[idx_c]
    assert "Candidate C" in neuron_c.chosen_candidate
    assert neuron_c.concrete_bounds.lower == 0.0  # Sound ReLU concrete lower bound is 0.0
    assert neuron_c.concrete_bounds.upper == 4.0

    print("\n[SUCCESS] ReLU area minimization decision logic verified!")


def test_inverted_interval_validation():
    """
    Verifies that constructing an inverted interval (lower > upper) raises ValueError.
    """
    from deeppoly_engine.bounds import Interval

    with pytest.raises(ValueError, match="cannot exceed upper bound"):
        Interval(2.0, 1.0)

    # Valid interval and exact point should not raise
    iv1 = Interval(1.0, 2.0)
    assert iv1.lower == 1.0 and iv1.upper == 2.0

    iv2 = Interval(0.5, 0.5)
    assert iv2.lower == 0.5 and iv2.upper == 0.5


def test_sigmoid_tanh_soundness():
    """
    Verifies mathematical soundness of Sigmoid and Tanh abstract transformers
    across multiple symmetric and asymmetric interval bounds.
    """
    from deeppoly_engine.domain import DeepPolyDomain
    from deeppoly_engine.bounds import Interval
    from deeppoly_engine.transformers import SigmoidTanhTransformer

    intervals = [(-2.0, 2.0), (-3.0, 1.0), (-0.5, 3.0), (1.0, 4.0), (-4.0, -1.0)]

    for l, u in intervals:
        # 1. Test Sigmoid
        dom_sig = DeepPolyDomain(num_inputs=1, input_intervals=[Interval(l, u)])
        idx_sig = SigmoidTanhTransformer.transform_neuron(dom_sig, 0, kind="sigmoid")
        st_sig = dom_sig.neurons[idx_sig]

        # 2. Test Tanh
        dom_tanh = DeepPolyDomain(num_inputs=1, input_intervals=[Interval(l, u)])
        idx_tanh = SigmoidTanhTransformer.transform_neuron(dom_tanh, 0, kind="tanh")
        st_tanh = dom_tanh.neurons[idx_tanh]

        xs = np.linspace(l, u, 200)
        for x in xs:
            # Sigmoid check
            y_sig = 1.0 / (1.0 + np.exp(-x))
            sig_low = float(st_sig.lower_form.coeffs[0] * x + st_sig.lower_form.bias)
            sig_high = float(st_sig.upper_form.coeffs[0] * x + st_sig.upper_form.bias)
            assert sig_low <= y_sig + 1e-6, f"Sigmoid lower violation at x={x}"
            assert sig_high >= y_sig - 1e-6, f"Sigmoid upper violation at x={x}"

            # Tanh check
            y_tanh = np.tanh(x)
            tanh_low = float(st_tanh.lower_form.coeffs[0] * x + st_tanh.lower_form.bias)
            tanh_high = float(st_tanh.upper_form.coeffs[0] * x + st_tanh.upper_form.bias)
            assert tanh_low <= y_tanh + 1e-6, f"Tanh lower violation at x={x}"
            assert tanh_high >= y_tanh - 1e-6, f"Tanh upper violation at x={x}"


def test_zero_width_point_input():
    """
    Verifies that when input bounds collapse to a single point (l_i == u_i),
    DeepPoly evaluates exact bounds where lower == upper bound matching concrete inference.
    """
    model = get_paper_example_network()
    point_input = np.array([0.5, -0.25], dtype=np.float64)

    report = DeepPolyVerifier.verify_feedforward(
        weights_list=model["weights"],
        biases_list=model["biases"],
        input_lower=point_input,
        input_upper=point_input,
        target_class=0,
        activation="relu"
    )

    # All neuron bounds should have width ~ 0
    for n in report.domain.neurons:
        assert n.concrete_bounds.width < 1e-4, f"Neuron {n.name} has non-zero width on point input: {n.concrete_bounds.width}"

    # Target logit x11 and competitor x12
    x11 = report.domain.neurons[10].concrete_bounds.lower
    x12 = report.domain.neurons[11].concrete_bounds.lower
    margin = report.margins[0].concrete_lower
    assert abs(margin - (x11 - x12)) < 1e-4


def test_verify_cli_dry_run():
    """
    Verifies that the CLI runner functions execute cleanly without exceptions.
    """
    from verify import run_paper_demo, run_mnist_demo
    # Run paper demo
    run_paper_demo(epsilon=0.0)
    # Run MNIST demo on sample 0 with small epsilon
    run_mnist_demo(sample_idx=0, epsilon=0.01, compare_ibp=True)

