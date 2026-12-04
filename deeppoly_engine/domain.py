"""
DeepPoly Abstract Domain: NeuronState and Domain State Container
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Dict, Any
import numpy as np

from .bounds import Interval, LinearForm


class NeuronRegime(str, Enum):
    INPUT = "INPUT"
    AFFINE = "AFFINE"
    RELU_INACTIVE = "RELU_INACTIVE"       # u <= 0: Output is identically 0
    RELU_ACTIVE = "RELU_ACTIVE"           # l >= 0: Output is identically x
    RELU_CROSSING = "RELU_CROSSING"       # l < 0 < u: Relaxed with convex approximation
    SIGMOID = "SIGMOID"
    TANH = "TANH"
    MAXPOOL = "MAXPOOL"
    MARGIN = "MARGIN"                     # Output difference variable x_target - x_other


@dataclass
class NeuronState:
    """
    Tracks symbolic relational constraints and concrete bounding interval
    for a single variable x_i in the DeepPoly abstract domain.
    """
    var_idx: int
    name: str
    lower_form: LinearForm      # a_i^<= (x)
    upper_form: LinearForm      # a_i^>= (x)
    concrete_bounds: Interval   # [l_i, u_i]
    regime: NeuronRegime
    layer_idx: int = 0
    
    # Metadata for ReLU relaxation visualization (Fig 4 in POPL '19)
    input_var_idx: Optional[int] = None
    input_bounds: Optional[Interval] = None
    area_candidate_b: Optional[float] = None  # Area when lower bound is 0 (Fig 4b)
    area_candidate_c: Optional[float] = None  # Area when lower bound is x (Fig 4c)
    chosen_candidate: Optional[str] = None    # "Candidate B (y >= 0)" or "Candidate C (y >= x)"
    upper_slope: Optional[float] = None       # lambda
    upper_intercept: Optional[float] = None   # mu

    def get_symbolic_strings(self, var_names: List[str]) -> Dict[str, str]:
        """
        Formats symbolic forms as human-readable algebraic expressions.
        """
        def format_form(lf: LinearForm) -> str:
            terms = []
            if abs(lf.bias) > 1e-6:
                terms.append(f"{lf.bias:+.3f}")
            for j in range(len(lf.coeffs)):
                c = lf.coeffs[j]
                if abs(c) > 1e-6:
                    target_name = var_names[j] if j < len(var_names) else f"x{j+1}"
                    if abs(c - 1.0) < 1e-6:
                        terms.append(f"+ {target_name}" if terms else f"{target_name}")
                    elif abs(c - (-1.0)) < 1e-6:
                        terms.append(f"- {target_name}")
                    else:
                        terms.append(f"{c:+.3f}*{target_name}")
            return " ".join(terms) if terms else "0.0"

        return {
            "lower": format_form(self.lower_form),
            "upper": format_form(self.upper_form),
            "concrete": f"[{self.concrete_bounds.lower:.4f}, {self.concrete_bounds.upper:.4f}]"
        }


class DeepPolyDomain:
    """
    Container representing the abstract state over n variables:
        a = < a^<=, a^>=, l, u >
    """
    def __init__(self, num_inputs: int, input_intervals: List[Interval], input_names: Optional[List[str]] = None):
        self.neurons: List[NeuronState] = []
        self.num_inputs = num_inputs

        if input_names is None:
            input_names = [f"x{i+1}" for i in range(num_inputs)]

        # Initialize input layer
        for i in range(num_inputs):
            intv = input_intervals[i]
            # Inputs have trivial symbolic forms: lower = l_i, upper = u_i
            lower_form = LinearForm.constant(intv.lower, dim=num_inputs)
            upper_form = LinearForm.constant(intv.upper, dim=num_inputs)
            st = NeuronState(
                var_idx=i,
                name=input_names[i],
                lower_form=lower_form,
                upper_form=upper_form,
                concrete_bounds=Interval(intv.lower, intv.upper),
                regime=NeuronRegime.INPUT,
                layer_idx=0
            )
            self.neurons.append(st)

    @property
    def total_vars(self) -> int:
        return len(self.neurons)

    def get_var_names(self) -> List[str]:
        return [n.name for n in self.neurons]

    def add_neuron(self, neuron: NeuronState) -> int:
        self.neurons.append(neuron)
        return len(self.neurons) - 1

    def get_concrete_bounds(self) -> List[Interval]:
        return [n.concrete_bounds for n in self.neurons]

    def get_input_bounds(self) -> List[Interval]:
        return [self.neurons[i].concrete_bounds for i in range(self.num_inputs)]
