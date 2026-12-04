"""
DeepPoly Abstract Domain: Interval and Linear Symbolic Forms
"""

from dataclasses import dataclass
from typing import Tuple, List, Optional
import numpy as np


@dataclass
class Interval:
    """
    Sound numerical interval [lower, upper] representing concrete variable bounds.
    """
    lower: float
    upper: float

    def __post_init__(self):
        if self.lower > self.upper:
            # Tolerates minor numerical precision drift (e.g. 1e-12)
            if self.lower - self.upper < 1e-9:
                mid = (self.lower + self.upper) / 2.0
                self.lower = mid
                self.upper = mid
            else:
                raise ValueError(
                    f"Invalid interval: lower bound ({self.lower}) cannot exceed upper bound ({self.upper})"
                )

    @property
    def width(self) -> float:
        return max(0.0, self.upper - self.lower)

    @property
    def center(self) -> float:
        return (self.lower + self.upper) / 2.0

    def contains(self, val: float) -> bool:
        return (self.lower - 1e-9) <= val <= (self.upper + 1e-9)

    def intersect(self, other: "Interval") -> "Interval":
        new_low = max(self.lower, other.lower)
        new_high = min(self.upper, other.upper)
        if new_low > new_high:
            new_low = new_high = (new_low + new_high) / 2.0
        return Interval(new_low, new_high)

    def add(self, other: "Interval") -> "Interval":
        return Interval(self.lower + other.lower, self.upper + other.upper)

    def sub(self, other: "Interval") -> "Interval":
        return Interval(self.lower - other.upper, self.upper - other.lower)

    def scale(self, factor: float) -> "Interval":
        if factor >= 0:
            return Interval(self.lower * factor, self.upper * factor)
        else:
            return Interval(self.upper * factor, self.lower * factor)


@dataclass
class LinearForm:
    """
    Linear symbolic expression of the form:
        f(x) = bias + sum_{j} coeffs[j] * x_j
    Used to track upper and lower relational polyhedral constraints in DeepPoly.
    """
    coeffs: np.ndarray  # 1D array of weights corresponding to variables 0..k-1
    bias: float = 0.0

    def __post_init__(self):
        if not isinstance(self.coeffs, np.ndarray):
            self.coeffs = np.array(self.coeffs, dtype=np.float64)
        else:
            self.coeffs = self.coeffs.astype(np.float64)

    @classmethod
    def constant(cls, val: float, dim: int) -> "LinearForm":
        return cls(coeffs=np.zeros(dim, dtype=np.float64), bias=float(val))

    @classmethod
    def from_sparse(cls, dim: int, terms: List[Tuple[float, int]], bias: float = 0.0) -> "LinearForm":
        coeffs = np.zeros(dim, dtype=np.float64)
        for coeff, var_idx in terms:
            if 0 <= var_idx < dim:
                coeffs[var_idx] += coeff
        return cls(coeffs=coeffs, bias=float(bias))

    @classmethod
    def variable(cls, var_idx: int, dim: int, coeff: float = 1.0) -> "LinearForm":
        coeffs = np.zeros(dim, dtype=np.float64)
        if var_idx < dim:
            coeffs[var_idx] = coeff
        return cls(coeffs=coeffs, bias=0.0)

    def evaluate_concrete(self, bounds: List[Interval]) -> Tuple[float, float]:
        """
        Computes concrete [lower, upper] scalar bounds given concrete intervals
        for each variable in the linear form.
        
        lower = bias + sum_{w_j >= 0} w_j * l_j + sum_{w_j < 0} w_j * u_j
        upper = bias + sum_{w_j >= 0} w_j * u_j + sum_{w_j < 0} w_j * l_j
        """
        low = self.bias
        high = self.bias

        num_vars = min(len(self.coeffs), len(bounds))
        for j in range(num_vars):
            w = float(self.coeffs[j])
            if w == 0.0:
                continue
            intv = bounds[j]
            if w > 0:
                low += w * intv.lower
                high += w * intv.upper
            else:
                low += w * intv.upper
                high += w * intv.lower

        return float(low), float(high)

    def add(self, other: "LinearForm") -> "LinearForm":
        max_dim = max(len(self.coeffs), len(other.coeffs))
        c1 = np.pad(self.coeffs, (0, max_dim - len(self.coeffs)))
        c2 = np.pad(other.coeffs, (0, max_dim - len(other.coeffs)))
        return LinearForm(coeffs=c1 + c2, bias=self.bias + other.bias)

    def sub(self, other: "LinearForm") -> "LinearForm":
        max_dim = max(len(self.coeffs), len(other.coeffs))
        c1 = np.pad(self.coeffs, (0, max_dim - len(self.coeffs)))
        c2 = np.pad(other.coeffs, (0, max_dim - len(other.coeffs)))
        return LinearForm(coeffs=c1 - c2, bias=self.bias - other.bias)

    def scale(self, factor: float) -> "LinearForm":
        return LinearForm(coeffs=self.coeffs * factor, bias=self.bias * factor)

    def format_as_string(self, var_names: Optional[List[str]] = None) -> str:
        """
        Formats the linear form as a clean algebraic expression.
        e.g., '1.000*x1 - 0.500*x2 + 2.000'
        """
        parts = []
        for j in range(len(self.coeffs)):
            c = float(self.coeffs[j])
            if abs(c) < 1e-6:
                continue
            name = var_names[j] if (var_names is not None and j < len(var_names)) else f"x{j+1}"
            if abs(c - 1.0) < 1e-6:
                part = f"+ {name}" if parts else f"{name}"
            elif abs(c - (-1.0)) < 1e-6:
                part = f"- {name}"
            else:
                if parts:
                    part = f"{c:+.3f}*{name}"
                else:
                    part = f"{c:.3f}*{name}"
            parts.append(part)

        if abs(self.bias) > 1e-6 or not parts:
            if parts:
                parts.append(f"{self.bias:+.3f}")
            else:
                parts.append(f"{self.bias:.3f}")

        return " ".join(parts)
