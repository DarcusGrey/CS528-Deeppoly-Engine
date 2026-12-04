"""
Unit Test: Exact Numerical Verification of POPL '19 Paper Running Example
Validates that our DeepPoly engine matches every variable's bounds in Figure 3.
"""

import pytest
import numpy as np
from deeppoly_engine import DeepPolyVerifier, Interval
from models.paper_example import get_paper_example_network


def test_paper_example_exact_match():
    model = get_paper_example_network()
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
    expected = model["expected_bounds"]

    print("\n--- DeepPoly Variables & Bounds ---")
    for i, neuron in enumerate(domain.neurons):
        var_name = f"x{i+1}"
        low = neuron.concrete_bounds.lower
        high = neuron.concrete_bounds.upper
        print(f"{var_name}: [{low:.4f}, {high:.4f}] - Regime: {neuron.regime.value}")
        if var_name in expected:
            exp_low, exp_high = expected[var_name]
            assert abs(low - exp_low) < 1e-4, f"Mismatch in {var_name} lower bound: got {low}, expected {exp_low}"
            assert abs(high - exp_high) < 1e-4, f"Mismatch in {var_name} upper bound: got {high}, expected {exp_high}"

    # Check margin variable x13 = x11 - x12
    margin_0_vs_1 = report.margins[0]
    print(f"\nMargin x11 - x12: [{margin_0_vs_1.concrete_lower:.4f}, {margin_0_vs_1.concrete_upper:.4f}]")
    assert abs(margin_0_vs_1.concrete_lower - 1.0) < 1e-4, f"Expected margin lower bound 1.0, got {margin_0_vs_1.concrete_lower}"
    assert abs(margin_0_vs_1.concrete_upper - 4.0) < 1e-4, f"Expected margin upper bound 4.0, got {margin_0_vs_1.concrete_upper}"

    # Verify certification
    assert report.is_robust is True
    print("\n[SUCCESS] Exact numerical agreement with POPL '19 Figure 3 achieved!")


def test_custom_linear_query_and_input_bounds():
    from deeppoly_engine import BackSubstitutionEngine
    model = get_paper_example_network()
    report = DeepPolyVerifier.verify_feedforward(
        weights_list=model["weights"],
        biases_list=model["biases"],
        input_lower=model["input_lower"],
        input_upper=model["input_upper"],
        target_class=0,
        activation="relu"
    )
    domain = report.domain

    # Check input bounds for x11
    lf, uf, intv = BackSubstitutionEngine.get_node_input_bounds(domain, 10)
    assert abs(intv.lower - 1.0) < 1e-4
    assert abs(intv.upper - 5.5) < 1e-4

    # Verify query x11 - x12 > 0
    query_res = BackSubstitutionEngine.verify_custom_query(domain, [(1.0, 10), (-1.0, 11)], ">", 0.0)
    assert query_res["verified"] is True
    assert abs(query_res["lower_bound"] - 1.0) < 1e-4
    assert abs(query_res["margin"] - 1.0) < 1e-4

    # Verify invalid query x11 - x12 > 2.0 (lower bound is 1.0 <= 2.0, so unverified)
    unverified_res = BackSubstitutionEngine.verify_custom_query(domain, [(1.0, 10), (-1.0, 11)], ">", 2.0)
    assert unverified_res["verified"] is False
    assert unverified_res["margin"] == -1.0


if __name__ == "__main__":
    test_paper_example_exact_match()
    test_custom_linear_query_and_input_bounds()
