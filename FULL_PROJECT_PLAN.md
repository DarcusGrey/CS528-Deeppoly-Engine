# Full Project Implementation Plan: DeepPoly Certification & Demonstration

**Project Title:** Certified Neural Network Robustness via DeepPoly Abstract Domain  
**Target Research Paper:** *An Abstract Domain for Certifying Neural Networks* (POPL 2019)  
**Authors:** Gagandeep Singh, Timon Gehr, Markus Püschel, Martin Vechev (ETH Zurich)  
**Target Verification Tool:** ERAN (ETH Robustness Analyzer for Neural Networks)  
**Deliverables:**
1. Complete Mathematical & Technical Reference (`DEEPPOLY_PAPER_REFERENCE.md`)
2. ERAN Installation, Benchmark Runs & Demonstration Guide (`ERAN_DEMO_GUIDE.md`)
3. Standalone Pure Python/NumPy DeepPoly Verification Engine (`deeppoly_engine/`)
4. Rotation Perturbation & Trace Partitioning Engine
5. Rich Interactive Streamlit Web Application (`app.py`) with ReLU Candidate Area Graphs
6. Presentation Deck Outline, Speaker Notes & Defense Manual (`PRESENTATION_PACK.md`)
7. Git-tracked offline repository and living changelog (`CHANGELOG.md`)

---

## 1. System Architecture Overview

```
CS528-Deeppoly-Engine/
├── DeepPoly.pdf                   # Original research paper
├── eran_instructions.txt          # Original tool instructions
├── FULL_PROJECT_PLAN.md           # Master engineering plan (This file)
├── WEBAPP_PLAN.md                 # Detailed WebApp design & visualization plan
├── CHANGELOG.md                   # Version tracking & change log
├── DEEPPOLY_PAPER_REFERENCE.md    # Exhaustive paper mathematical breakdown
├── ERAN_DEMO_GUIDE.md             # ERAN setup, command guide, and test logs
├── PRESENTATION_PACK.md           # Slide deck, speaker notes, Q&A defense
├── ERAN/                          # Cloned ERAN framework (ETH SRI)
│   ├── tf_verify/
│   └── ...
├── deeppoly_engine/               # Standalone Python DeepPoly implementation
│   ├── __init__.py
│   ├── bounds.py                  # Interval & LinearSymbolicExpression representations
│   ├── domain.py                  # AbstractElement managing a_i<=, a_i>=, [l_i, u_i]
│   ├── transformers.py            # Affine, ReLU (area-min rule), Sigmoid, Tanh, MaxPool
│   ├── backsub.py                 # Recursive back-substitution engine
│   ├── verifier.py                # Multi-class output margin verification (x_k - x_j > 0)
│   ├── baselines.py               # Interval Bound Propagation (IBP / Box domain) comparator
│   └── rotation.py                # Bilinear interpolation (Alg 1) & trace partitioning
├── models/                        # Pre-packaged models (Paper 4-layer net, MNIST)
│   ├── paper_example.py           # Fig. 2/3 exact weights and biases
│   └── mnist_model.py             # Trained lightweight MNIST feedforward network
├── tests/                         # Rigorous unit & integration tests
│   ├── test_paper_example.py      # Verifies exact numerical match with POPL '19 Fig. 3
│   ├── test_relu_transformers.py  # Tests active, inactive, and crossing cases
│   ├── test_soundness.py          # Property-based testing: random samples inside [l, u]
│   └── test_rotation.py           # Validates trace partitioning output bounds
└── app.py                         # Interactive Streamlit WebApp
```

---

## 2. Six-Phase Implementation Roadmap

### Phase 1: DeepPoly Technical Reference Document (`DEEPPOLY_PAPER_REFERENCE.md`)
* **Objective:** Produce a complete, standalone academic/technical reference summarizing every theorem, proof sketch, constraint rule, and numerical step of the POPL 2019 paper.
* **Key Sections:**
  1. *Introduction & Background:* Neural network safety, adversarial threat models ($L_\infty$-norm, geometric rotations), NP-completeness of exact verification.
  2. *The Abstract Interpretation Framework:* Concrete semantics vs abstract semantics, Galois connections, soundness criterion $T_f(\gamma(a)) \subseteq \gamma(T_f^\#(a))$.
  3. *The DeepPoly Abstract Domain ($\mathcal{A}_n$):*
     * Lower polyhedral constraint: $a_i^\le(x) = v_i^\le + \sum_{j < i} w_{i,j}^\le x_j$.
     * Upper polyhedral constraint: $a_i^\ge(x) = v_i^\ge + \sum_{j < i} w_{i,j}^\ge x_j$.
     * Concrete bounding intervals $[l_i, u_i]$ satisfying the domain invariant $\gamma_n(a) \subseteq \prod [l_i, u_i]$.
     * Linear constraint complexity: exactly $2n$ constraints across $n$ neurons.
  4. *Abstract Transformers:*
     * Affine layer: symbolic equality propagation and recursive back-substitution.
     * ReLU: active case ($l \ge 0$), inactive case ($u \le 0$), crossing case ($l < 0 < u$). Derivation of the upper chord $\lambda x + \mu$ and lower bound selection based on area minimization:
       $$\text{Area}_b = \frac{1}{2} u (u - l) \quad \text{vs.} \quad \text{Area}_c = \frac{1}{2} (-l)(u - l)$$
       Decision rule: if $u \le -l$, choose $x \ge 0$; else choose $x \ge x$.
     * Sigmoid, Tanh, and MaxPool transformers.
  5. *Complete Numerical Trace of Figure 2 & 3:*
     * Inputs $x_1, x_2 \in [-1, 1]$.
     * Layer 1 Affine: $x_3, x_4 \in [-2, 2]$.
     * Layer 1 ReLU: $x_5, x_6 \in [0, 2]$.
     * Layer 2 Affine: $x_7 \in [0, 3], x_8 \in [-2, 2]$.
     * Layer 2 ReLU: $x_9 \in [0, 3], x_{10} \in [0, 2]$.
     * Layer 3 Affine: $x_{11} \in [1, 5.5], x_{12} \in [0, 2]$.
     * Output Difference: $x_{13} = x_{11} - x_{12} \implies l_{13} = 1.0 > 0$ (Robustness Certified).
  6. *Rotation Verification & Trace Partitioning:* Algorithm 1 analysis, bilinear grid interpolation, batching mechanism.

---

### Phase 2: ERAN Tool Installation, Build & Demonstration Execution
* **Objective:** Install, compile, and run ERAN directly within `ERAN/` via local WSL2 Ubuntu, executing sample verification jobs and documenting the demonstration workflow.
* **Tasks:**
  1. Clone `https://github.com/eth-sri/ERAN.git` into `ERAN/`.
  2. Setup prerequisites inside WSL2 (m4, autoconf, libtool, gmp, mpfr, cddlib, ELINA).
  3. Compile ELINA in CPU mode with DeepPoly support.
  4. Download benchmark ONNX models (e.g., `mnist_relu_3_50.onnx`).
  5. Execute verification commands:
     ```bash
     python3 . --netname models/mnist_relu_3_50.onnx --epsilon 0.05 --domain deeppoly --dataset mnist
     ```
  6. Document the complete setup, CLI arguments, benchmark outputs, and troubleshooting in `ERAN_DEMO_GUIDE.md`.

---

### Phase 3: Standalone DeepPoly Verification Engine (Core Architecture)
* **Objective:** Implement a clean, self-contained, high-performance pure Python/NumPy verification engine that mirrors the paper's algorithms without external native C++ dependencies.
* **Component Architecture:**
  1. `bounds.py`:
     * `Interval`: Arithmetic operations $[l_1, u_1] \oplus [l_2, u_2]$, intersection, width, center.
     * `LinearSymbolicExpression`: Coeffs vector $w$ and bias $v$. Vectorized evaluation over interval boxes.
  2. `transformers.py`:
     * `AffineTransformer`: Dense matrix multiplication $W x + b$, convolutional unfold for conv layers.
     * `ReLUTransformer`: Full implementation of Fig. 4 convex approximations. Computes both candidate areas $\text{Area}_b$ and $\text{Area}_c$, selects the minimum area, and records both candidates for visual comparison in the WebApp.
     * `SigmoidTanhTransformer`: Tangent and secant approximations.
     * `MaxPoolTransformer`: Upper/lower sound approximations.
  3. `backsub.py`:
     * `BackSubstitutionEngine`: Iteratively expands linear forms backward through earlier layers. For each variable $x_j$, substitutes $a_j^\le$ when coefficient $w_j \ge 0$, and $a_j^\ge$ when $w_j < 0$. Terminates at input variables $x_1, \dots, x_p$ to yield tight concrete bounds.
  4. `verifier.py`:
     * `DeepPolyVerifier`: Given network and input region $X_0 \pm \epsilon$:
       * Forward abstract pass computing all layer bounds.
       * Margin analysis: for top predicted class $k$ and each competitor $j \ne k$, constructs $x_{diff} = x_k - x_j$, derives $l(x_{diff})$ via back-substitution.
       * Outputs full certificate: `is_robust = all(l_diff > 0)`.
  5. `baselines.py`:
     * `IBPVerifier`: Interval Bound Propagation baseline to prove DeepPoly's superiority in avoiding over-approximation errors.

---

### Phase 4: Rotation Perturbation & Trace Partitioning Module
* **Objective:** Implement Algorithm 1 from Section 5 of the POPL '19 paper to verify neural network robustness against geometric rotations with linear interpolation.
* **Components:**
  1. `Rotate(image, theta)`: Exact Python implementation of Algorithm 1.
  2. `IntervalRotate(image_interval, theta_interval)`: Derives sound lower and upper bounds on rotated pixel intensities over angle range $[\alpha, \beta]$.
  3. `TracePartitioningVerifier`:
     * Divides $[\alpha, \beta]$ into $N$ batches, each further divided into $M$ sub-intervals.
     * Computes the bounding box of rotated images per batch.
     * Evaluates DeepPoly on each bounding box.
     * Network is certified if robust across all partitions.

---

### Phase 5: Interactive Visual WebApp (Streamlit)
* **Objective:** Deliver a rich, interactive, presentation-ready web application (`app.py`).
* **Interactive Modules:**
  1. *Paper Running Example:* Interactive 4-layer network, step-by-step bounds table, clickable neuron back-substitution tree.
  2. *ReLU Geometry & Area Visualizer (Requested Enhancement):*
     * Interactive Plotly graph showing the ReLU function $y = \max(0, x)$.
     * Side-by-side plots of **Candidate B** ($y \ge 0$) and **Candidate C** ($y \ge x$), the upper chord, and the exact convex hull (Fig 4a).
     * Visual shading of triangle areas $\text{Area}_b$ and $\text{Area}_c$.
     * Dynamic label showing the chosen lower bound based on the minimum area rule.
  3. *Custom Network Playground:*
     * Custom layer dimensions, editable weights/biases, custom inputs and perturbation budgets.
     * Real-time verification output and margin bounds.
  4. *MNIST Robustness Explorer:*
     * Digit sample selector (0-9).
     * Perturbation slider $\epsilon \in [0.001, 0.300]$.
     * Visual comparison: Original image vs. Lower Bound image vs. Upper Bound image.
     * DeepPoly vs. IBP side-by-side margin comparison chart.
     * Active / Inactive / Crossing neuron distribution bar charts.
  5. *Rotation & Trace Partitioning Demonstrator:*
     * Interactive angle range $[\alpha, \beta]$, batch size slider.
     * Rotated interval display and multi-partition verification status.

---

### Phase 6: Verification, Testing & Team Presentation Playbook
* **Objective:** Thoroughly test the implementation and equip the team with complete presentation and demonstration assets.
* **Testing:**
  * Exact numerical test on the POPL '19 running example (validating $x_1$ through $x_{13}$).
  * Unit tests on ReLU transformers under all three regimes.
  * Property-based soundness tests: randomly sampling $10^4$ points within input bounds and verifying they strictly fall within concrete bounds $[l_i, u_i]$ for all neurons.
* **Documentation & Presentation Pack (`PRESENTATION_PACK.md`):**
  * 20-slide structured presentation outline.
  * Speaker talking points and high-level intuition summaries.
  * Theoretical Q&A defense for academic audiences.
  * WebApp demonstration script and ERAN execution walkthrough.

---

## 3. Git Version Control Strategy
* Repository is strictly offline with no remote.
* Meaningful, atomic commits after each phase completion.
* Living `CHANGELOG.md` updated at every step.
