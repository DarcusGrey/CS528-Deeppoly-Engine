"""
DeepPoly Back-Substitution Engine:
Recursively evaluates concrete bounds by substituting symbolic polyhedral constraints
backward through layers until reaching the input layer.
"""

from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional
import numpy as np

from .bounds import Interval, LinearForm
from .domain import DeepPolyDomain, NeuronState, NeuronRegime


@dataclass
class BackSubStep:
    step_idx: int
    variable_index_replaced: int
    variable_name_replaced: str
    resulting_expression: LinearForm
    direction: str  # "LOWER" or "UPPER"


class BackSubstitutionEngine:
    """
    Executes symbolic back-substitution across the abstract domain.
    """

    @staticmethod
    def backsubstitute(
        domain: DeepPolyDomain,
        initial_lower_form: LinearForm,
        initial_upper_form: LinearForm,
        record_trace: bool = False
    ) -> Tuple[Interval, Dict[str, Any]]:
        """
        Computes tight concrete bounds [lower, upper] for given linear forms
        by backward substitution to input neurons.
        
        Returns:
            (Interval(lower, upper), trace_dict)
        """
        num_inputs = domain.num_inputs
        trace = {"lower_steps": [], "upper_steps": []}

        # -------------------------------------------------------------
        # 1. Compute Concrete Lower Bound
        # -------------------------------------------------------------
        curr_lower = LinearForm(coeffs=initial_lower_form.coeffs.copy(), bias=float(initial_lower_form.bias))
        
        # We substitute variables backward from max index down to num_inputs
        max_idx = len(curr_lower.coeffs) - 1
        for j in range(max_idx, num_inputs - 1, -1):
            if j >= len(domain.neurons):
                continue
            wj = float(curr_lower.coeffs[j])
            if abs(wj) < 1e-12:
                continue

            target_neuron = domain.neurons[j]
            # Replace x_j:
            # If w_j > 0: substitute target_neuron.lower_form
            # If w_j < 0: substitute target_neuron.upper_form
            sub_form = target_neuron.lower_form if wj > 0 else target_neuron.upper_form

            # Build new coeffs
            # curr_lower = curr_lower without wj*x_j + wj * sub_form
            # In place: curr_lower <- curr_lower - wj*x_j + wj*sub_form  (sub_form only uses x_0..x_{j-1})
            curr_lower.coeffs[j] = 0.0
            k = len(sub_form.coeffs)
            curr_lower.coeffs[:k] += wj * sub_form.coeffs
            curr_lower.bias += wj * sub_form.bias

            if record_trace:
                trace["lower_steps"].append(
                    BackSubStep(
                        step_idx=len(trace["lower_steps"]) + 1,
                        variable_index_replaced=j,
                        variable_name_replaced=target_neuron.name,
                        resulting_expression=LinearForm(curr_lower.coeffs.copy(), curr_lower.bias),
                        direction="LOWER"
                    )
                )

        # Evaluate curr_lower over input concrete bounds
        input_bounds = domain.get_input_bounds()
        concrete_lower, _ = curr_lower.evaluate_concrete(input_bounds)
        trace["final_lower_form"] = curr_lower

        # -------------------------------------------------------------
        # 2. Compute Concrete Upper Bound
        # -------------------------------------------------------------
        curr_upper = LinearForm(coeffs=initial_upper_form.coeffs.copy(), bias=float(initial_upper_form.bias))

        max_idx = len(curr_upper.coeffs) - 1
        for j in range(max_idx, num_inputs - 1, -1):
            if j >= len(domain.neurons):
                continue
            wj = float(curr_upper.coeffs[j])
            if abs(wj) < 1e-12:
                continue

            target_neuron = domain.neurons[j]
            # Replace x_j:
            # If w_j > 0: substitute target_neuron.upper_form
            # If w_j < 0: substitute target_neuron.lower_form
            sub_form = target_neuron.upper_form if wj > 0 else target_neuron.lower_form

            curr_upper.coeffs[j] = 0.0
            k = len(sub_form.coeffs)
            curr_upper.coeffs[:k] += wj * sub_form.coeffs
            curr_upper.bias += wj * sub_form.bias

            if record_trace:
                trace["upper_steps"].append(
                    BackSubStep(
                        step_idx=len(trace["upper_steps"]) + 1,
                        variable_index_replaced=j,
                        variable_name_replaced=target_neuron.name,
                        resulting_expression=LinearForm(curr_upper.coeffs.copy(), curr_upper.bias),
                        direction="UPPER"
                    )
                )

        # Evaluate curr_upper over input concrete bounds
        _, concrete_upper = curr_upper.evaluate_concrete(input_bounds)
        trace["final_upper_form"] = curr_upper

        return Interval(lower=concrete_lower, upper=concrete_upper), trace

    @staticmethod
    def get_node_input_bounds(
        domain: DeepPolyDomain,
        var_idx: int
    ) -> Tuple[LinearForm, LinearForm, Interval]:
        """
        Computes the accumulated symbolic lower/upper forms in terms of input variables
        and the concrete interval for variable var_idx.
        """
        if var_idx < domain.num_inputs:
            # Inputs: trivial identity form
            n = domain.neurons[var_idx]
            lf = LinearForm.variable(var_idx, domain.num_inputs, 1.0)
            uf = LinearForm.variable(var_idx, domain.num_inputs, 1.0)
            return lf, uf, n.concrete_bounds

        total_vars = domain.total_vars
        init_lower = LinearForm.variable(var_idx, total_vars, coeff=1.0)
        init_upper = LinearForm.variable(var_idx, total_vars, coeff=1.0)
        interval, trace = BackSubstitutionEngine.backsubstitute(domain, init_lower, init_upper)
        
        # Truncate coefficients to input dimension
        num_in = domain.num_inputs
        final_low = LinearForm(trace["final_lower_form"].coeffs[:num_in], trace["final_lower_form"].bias)
        final_up = LinearForm(trace["final_upper_form"].coeffs[:num_in], trace["final_upper_form"].bias)
        return final_low, final_up, interval

    @staticmethod
    def verify_custom_query(
        domain: DeepPolyDomain,
        terms: List[Tuple[float, int]],
        operator: str,
        threshold: float
    ) -> Dict[str, Any]:
        """
        Soundly verifies an arbitrary linear safety condition:
            sum_k (c_k * x_k) [operator] threshold
        e.g., 1.0 * x11 - 1.0 * x12 > 0.0
        """
        total_vars = domain.total_vars
        init_form = LinearForm.from_sparse(dim=total_vars, terms=terms, bias=0.0)
        interval, trace = BackSubstitutionEngine.backsubstitute(domain, init_form, init_form)

        low = float(interval.lower)
        high = float(interval.upper)

        if operator == ">":
            verified = low > threshold
            margin = low - threshold
        elif operator == ">=":
            verified = low >= threshold
            margin = low - threshold
        elif operator == "<":
            verified = high < threshold
            margin = threshold - high
        elif operator == "<=":
            verified = high <= threshold
            margin = threshold - high
        else:
            raise ValueError(f"Unknown operator: {operator}")

        num_in = domain.num_inputs
        input_low = LinearForm(trace["final_lower_form"].coeffs[:num_in], trace["final_lower_form"].bias)
        input_up = LinearForm(trace["final_upper_form"].coeffs[:num_in], trace["final_upper_form"].bias)

        return {
            "verified": verified,
            "operator": operator,
            "threshold": threshold,
            "lower_bound": low,
            "upper_bound": high,
            "margin": margin,
            "input_lower_form": input_low,
            "input_upper_form": input_up,
        }
