# ERAN Tool Guide & Demonstration Reference

**Tool Name:** ERAN (ETH Robustness Analyzer for Neural Networks)  
**Authors/Lab:** SRI Lab, Department of Computer Science, ETH Zurich  
**Official Repository:** https://github.com/eth-sri/eran  
**Local Repository Path:** `ERAN/` (clone it into the repository root; it is not included)  
**Core Publications:** POPL 2019 (DeepPoly), NeurIPS 2018 (DeepZ), ICLR 2019 (RefineZono), NeurIPS 2019 (RefinePoly), MLSys 2021 (GPUPoly)

---

## 1. What ERAN Is & How It Operates

ERAN is the state-of-the-art formal verifier for deep neural networks based on **abstract interpretation**. It verifies whether a neural network satisfies mathematical specifications (such as certified robustness against adversarial perturbations) without requiring brute-force enumeration.

### Architecture Overview

```
┌────────────────────────────────────────────────────────┐
│                   Python Front-End                     │
│  - tf_verify/__main__.py: CLI entry point              │
│  - analyzer.py: Orchestrates abstract verification     │
│  - onnx_translator.py: Parses ONNX neural network graphs│
│  - deeppoly_nodes.py: DeepPoly layer abstractions      │
└──────────────────────────┬─────────────────────────────┘
                           │ (ctypes FFI)
┌──────────────────────────▼─────────────────────────────┐
│                 ELINA C/C++ Engine                     │
│  - libfppoly.so: Floating Point Polyhedra (DeepPoly)   │
│  - libelina.so: Linear expressions, intervals, managers │
│  - backsubstitute.c: C-accelerated backward pass        │
│  - relu_approx.c: POPL '19 area-minimizing relaxation  │
└──────────────────────────┬─────────────────────────────┘
                           │
┌──────────────────────────▼─────────────────────────────┐
│           Mathematical Libraries & Solvers             │
│  - GMP & MPFR: Arbitrary precision floating-point       │
│  - CDDLib: Exact polyhedral computation                │
│  - Gurobi Optimizer: MILP solver (complete verification)│
└────────────────────────────────────────────────────────┘
```

---

## 2. Command-Line Arguments & Options

When invoking ERAN via `tf_verify`:
```bash
python3 . --netname <PATH> --epsilon <FLOAT> --domain <DOMAIN> --dataset <DATASET> [OPTIONS]
```

### Key CLI Parameters:
* `--netname`: Path to the trained network file (`.onnx` or `.pyt`).
* `--epsilon`: Bound for the $L_\infty$-norm perturbation (e.g. `0.02`, `0.05`, `0.10`).
* `--domain`: The numerical abstract domain:
  * `deeppoly` *(Default from paper)*: Floating-point polyhedra with intervals and back-substitution.
  * `deepzono`: Zonotope abstract domain (DeepZ / AI2).
  * `refinepoly`: DeepPoly combined with MILP refinement.
* `--dataset`: `mnist`, `cifar10`, or `acasxu`.
* `--use_area_heuristic`: Boolean (`True`/`False`). Enforces the POPL 2019 area-minimizing rule for crossing ReLUs.
* `--complete`: Boolean. Enables exact MILP solving using DeepPoly bounds to avoid false negatives.
* `--numproc`: Number of parallel CPU threads to use.

---

## 3. Interpreting ERAN Execution Outputs

During execution across dataset test samples, ERAN prints one of three verdicts per image:
1. `Verified safe`: DeepPoly proved that under all perturbations inside the $\epsilon$-ball, the network output for the ground-truth label strictly exceeds all competing classes.
2. `Verified unsafe`: The analyzer found a concrete adversarial image within the $\epsilon$-ball that causes misclassification.
3. `Failed`: The over-approximation was too loose to guarantee safety, but no concrete counterexample was found within timeout.

At completion, ERAN prints the summary statistics:
* **Certified Robustness Ratio:** Fraction of correctly classified test images that are provably robust.
* **Average Analysis Time:** Time per image in seconds.

---

## 4. Benchmark Execution with Downloaded Models

The ELINA C backend and DeepPoly library (`libfppoly.so`) have been successfully compiled in the local environment (`ERAN/local_install/lib/`) alongside GMP 6.1.2, MPFR 4.1.0, and CDDLib 0.94m.

To run ERAN on the downloaded benchmark network `mnist_relu_3_50.onnx`:

```bash
cd ERAN/tf_verify
export LD_LIBRARY_PATH="$(pwd)/../local_install/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$(pwd)/../ELINA/python_interface:$PYTHONPATH"

# 1. DeepPoly certification on MNIST with epsilon = 0.05:
python3 . --netname ../../models/mnist_relu_3_50.onnx --epsilon 0.05 --domain deeppoly --dataset mnist

# 2. Comparing with DeepZ (Zonotope) on the same network:
python3 . --netname ../../models/mnist_relu_3_50.onnx --epsilon 0.05 --domain deepzono --dataset mnist

# 3. Running with complete MILP verification:
python3 . --netname ../../models/mnist_relu_3_50.onnx --epsilon 0.05 --domain deeppoly --dataset mnist --complete True
```

---

## 5. ERAN vs. Our Standalone Visual Studio

To ensure your team gives a stand-out presentation, here is how the two tools complement each other:

| Feature | ERAN (C++ / ELINA) | Our Visual Studio (`app.py`) |
| :--- | :--- | :--- |
| **Primary Purpose** | High-throughput command-line batch verifier | Interactive presentation & explanation platform |
| **Dependencies** | Linux/WSL, GCC, GMP, MPFR, CDD, Gurobi | Pure Python 3 (Streamlit, NumPy, Plotly) |
| **Inspection** | Terminal summary logs | Clickable back-substitution trees & intermediate matrices |
| **ReLU Visuals** | None (computed in C) | Interactive Plotly curves, shaded candidate areas (Fig 4) |
| **Audience Fit** | Automated CI / Large-scale benchmarks | Live demo, stakeholder walk-throughs, oral defense |
