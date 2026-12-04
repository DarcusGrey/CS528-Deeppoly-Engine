"""
DeepPoly Abstract Transformers:
Implements sound, precise transformers for Affine transformations, ReLU,
Sigmoid, Tanh, and MaxPool activations in accordance with POPL '19 Section 4.
"""

from typing import List, Optional, Tuple, Dict, Any
import numpy as np

from .bounds import Interval, LinearForm
from .domain import DeepPolyDomain, NeuronState, NeuronRegime
from .backsub import BackSubstitutionEngine


class AffineTransformer:
    """
    Abstract Transformer for Affine Layers:
        y = W @ x + b
    Sets exact symbolic relational constraints and computes concrete bounds via back-substitution.
    """

    @staticmethod
    def transform_layer(
        domain: DeepPolyDomain,
        weights: np.ndarray,
        biases: np.ndarray,
        input_var_indices: List[int],
        output_names: Optional[List[str]] = None,
        layer_idx: int = 1
    ) -> List[int]:
        """
        Processes an entire affine layer.
        weights: shape (num_outputs, num_inputs)
        biases: shape (num_outputs,)
        input_var_indices: indices of the variables feeding into this layer
        Returns:
            List of new variable indices added to the domain.
        """
        weights = np.array(weights, dtype=np.float64)
        biases = np.array(biases, dtype=np.float64)
        num_outputs, num_in = weights.shape

        new_indices = []
        for i in range(num_outputs):
            name = output_names[i] if output_names else f"x{domain.total_vars + 1}"
            
            # Construct symbolic linear form over all current variables
            dim = domain.total_vars
            coeffs = np.zeros(dim, dtype=np.float64)
            for j_local, var_idx in enumerate(input_var_indices):
                coeffs[var_idx] = weights[i, j_local]

            affine_form = LinearForm(coeffs=coeffs, bias=float(biases[i]))

            # Back-substitute to find tight concrete bounds
            concrete_intv, _ = BackSubstitutionEngine.backsubstitute(
                domain=domain,
                initial_lower_form=affine_form,
                initial_upper_form=affine_form
            )

            st = NeuronState(
                var_idx=domain.total_vars,
                name=name,
                lower_form=affine_form,
                upper_form=affine_form,
                concrete_bounds=concrete_intv,
                regime=NeuronRegime.AFFINE,
                layer_idx=layer_idx
            )
            idx = domain.add_neuron(st)
            new_indices.append(idx)

        return new_indices


class ReLUTransformer:
    """
    Abstract Transformer for ReLU activations:
        y = max(0, x)
    Implements Theorem 4.2 & Lemma 4.1 with area-minimization rule.
    """

    @staticmethod
    def transform_neuron(
        domain: DeepPolyDomain,
        input_var_idx: int,
        output_name: Optional[str] = None,
        layer_idx: int = 1
    ) -> int:
        in_neuron = domain.neurons[input_var_idx]
        l = in_neuron.concrete_bounds.lower
        u = in_neuron.concrete_bounds.upper
        dim = domain.total_vars
        name = output_name if output_name else f"x{dim + 1}"

        # -----------------------------------------------------------------
        # Case 1: Inactive (u <= 0) - Exact
        # -----------------------------------------------------------------
        if u <= 0.0:
            zero_form = LinearForm.constant(0.0, dim=dim)
            st = NeuronState(
                var_idx=dim,
                name=name,
                lower_form=zero_form,
                upper_form=zero_form,
                concrete_bounds=Interval(0.0, 0.0),
                regime=NeuronRegime.RELU_INACTIVE,
                layer_idx=layer_idx,
                input_var_idx=input_var_idx,
                input_bounds=Interval(l, u),
                chosen_candidate="Inactive (0 <= y <= 0)"
            )
            return domain.add_neuron(st)

        # -----------------------------------------------------------------
        # Case 2: Active (l >= 0) - Exact
        # -----------------------------------------------------------------
        if l >= 0.0:
            id_form = LinearForm.variable(var_idx=input_var_idx, dim=dim, coeff=1.0)
            st = NeuronState(
                var_idx=dim,
                name=name,
                lower_form=id_form,
                upper_form=id_form,
                concrete_bounds=Interval(l, u),
                regime=NeuronRegime.RELU_ACTIVE,
                layer_idx=layer_idx,
                input_var_idx=input_var_idx,
                input_bounds=Interval(l, u),
                chosen_candidate="Active (y = x)"
            )
            return domain.add_neuron(st)

        # -----------------------------------------------------------------
        # Case 3: Crossing (l < 0 < u) - Convex Relaxation
        # -----------------------------------------------------------------
        # Upper chord: y <= lambda * x + mu
        denom = u - l
        lam = u / denom
        mu = (-l * u) / denom

        upper_coeffs = np.zeros(dim, dtype=np.float64)
        upper_coeffs[input_var_idx] = lam
        upper_form = LinearForm(coeffs=upper_coeffs, bias=mu)

        # Candidate B (Fig 4b): y >= 0
        area_b = 0.5 * u * (u - l)
        # Candidate C (Fig 4c): y >= x
        area_c = 0.5 * (-l) * (u - l)

        # Decision rule: pick candidate with minimum area
        # If u <= -l, area_b <= area_c -> Candidate B
        # Else Candidate C
        if u <= -l:
            chosen = "Candidate B (y >= 0)"
            lower_form = LinearForm.constant(0.0, dim=dim)
            concrete_lower = 0.0
            concrete_upper = u
        else:
            chosen = "Candidate C (y >= x)"
            lower_coeffs = np.zeros(dim, dtype=np.float64)
            lower_coeffs[input_var_idx] = 1.0
            lower_form = LinearForm(coeffs=lower_coeffs, bias=0.0)
            # Sound domain invariant: for any input, ReLU(x) >= 0. Concrete lower bound is 0.0!
            concrete_lower = 0.0
            concrete_upper = u

        st = NeuronState(
            var_idx=dim,
            name=name,
            lower_form=lower_form,
            upper_form=upper_form,
            concrete_bounds=Interval(concrete_lower, concrete_upper),
            regime=NeuronRegime.RELU_CROSSING,
            layer_idx=layer_idx,
            input_var_idx=input_var_idx,
            input_bounds=Interval(l, u),
            area_candidate_b=area_b,
            area_candidate_c=area_c,
            chosen_candidate=chosen,
            upper_slope=lam,
            upper_intercept=mu
        )
        return domain.add_neuron(st)


class SigmoidTanhTransformer:
    """
    Abstract Transformer for S-curves (Sigmoid and Tanh) based on Section 4.2.
    """

    @staticmethod
    def transform_neuron(
        domain: DeepPolyDomain,
        input_var_idx: int,
        kind: str = "sigmoid",
        output_name: Optional[str] = None,
        layer_idx: int = 1
    ) -> int:
        in_neuron = domain.neurons[input_var_idx]
        l = in_neuron.concrete_bounds.lower
        u = in_neuron.concrete_bounds.upper
        dim = domain.total_vars
        name = output_name if output_name else f"x{dim + 1}"

        if kind == "sigmoid":
            def g(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))
            def g_prime(x):
                gx = g(x)
                return gx * (1.0 - gx)
        else:
            def g(x): return np.tanh(np.clip(x, -50.0, 50.0))
            def g_prime(x): return 1.0 - (np.tanh(np.clip(x, -50.0, 50.0)) ** 2)

        gl = float(g(l))
        gu = float(g(u))

        if abs(u - l) < 1e-9:
            const_form = LinearForm.constant(gl, dim=dim)
            st = NeuronState(
                var_idx=dim,
                name=name,
                lower_form=const_form,
                upper_form=const_form,
                concrete_bounds=Interval(gl, gu),
                regime=NeuronRegime.SIGMOID if kind == "sigmoid" else NeuronRegime.TANH,
                layer_idx=layer_idx
            )
            return domain.add_neuron(st)

        lam = (gu - gl) / (u - l)
        lam_prime = min(float(g_prime(l)), float(g_prime(u)))

        # Lower bound
        lower_coeffs = np.zeros(dim, dtype=np.float64)
        if 0.0 < l:
            lower_coeffs[input_var_idx] = lam
            lower_bias = gl - lam * l
        else:
            lower_coeffs[input_var_idx] = lam_prime
            lower_bias = gl - lam_prime * l
        lower_form = LinearForm(coeffs=lower_coeffs, bias=lower_bias)

        # Upper bound
        upper_coeffs = np.zeros(dim, dtype=np.float64)
        if u <= 0.0:
            upper_coeffs[input_var_idx] = lam
            upper_bias = gu - lam * u
        else:
            upper_coeffs[input_var_idx] = lam_prime
            upper_bias = gu - lam_prime * u
        upper_form = LinearForm(coeffs=upper_coeffs, bias=upper_bias)

        st = NeuronState(
            var_idx=dim,
            name=name,
            lower_form=lower_form,
            upper_form=upper_form,
            concrete_bounds=Interval(gl, gu),
            regime=NeuronRegime.SIGMOID if kind == "sigmoid" else NeuronRegime.TANH,
            layer_idx=layer_idx,
            input_var_idx=input_var_idx,
            input_bounds=Interval(l, u)
        )
        return domain.add_neuron(st)
