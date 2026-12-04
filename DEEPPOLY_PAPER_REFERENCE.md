# DeepPoly: Complete Theoretical & Technical Reference

**Paper:** *An Abstract Domain for Certifying Neural Networks*  
**Authors:** Gagandeep Singh, Timon Gehr, Markus Püschel, Martin Vechev (Department of Computer Science, ETH Zurich)  
**Publication:** Proceedings of the ACM on Programming Languages (POPL), Vol. 3, Article 41, January 2019  
**Reference Tool:** ERAN (ETH Robustness Analyzer for Neural Networks) — https://github.com/eth-sri/eran

---

## 1. Executive Summary & Problem Formulation

### 1.1 The Challenge
Deep neural networks (DNNs) achieve state-of-the-art accuracy in computer vision, robotics, and safety-critical domains, but are notoriously vulnerable to **adversarial perturbations**—imperceptible changes to input pixels that cause catastrophic misclassifications.
* **Empirical Testing is Insufficient:** Testing finite sample attacks (e.g. FGSM, PGD, CW) can demonstrate vulnerability, but **cannot prove safety**. An image with $784$ pixels under binary pixel flips yields $2^{784}$ possible adversarial inputs—far beyond brute-force evaluation.
* **Exact Verification is Infeasible:** Exact methods based on SMT (Satisfiability Modulo Theories like Reluplex) or Mixed Integer Linear Programming (MILP) are NP-complete and fail to scale beyond a few hundred neurons.
* **Existing Abstract Domains Fall Short:**
  * **Box / Interval Bound Propagation (IBP):** Fast ($O(n)$) but drastically over-approximates dependencies, causing verification to fail for small $\epsilon$.
  * **Convex Polyhedra:** Exact relational tracking, but exponentially slow ($O(2^n)$ constraints per layer).
  * **Zonotopes (AI2, DeepZ):** Symmetric approximations that cannot tightly enclose asymmetric activations like ReLU.

### 1.2 The DeepPoly Innovation
DeepPoly introduces a **relational abstract domain $\mathcal{A}_n$** tailored specifically to neural network structures that achieves both **soundness, high precision, and polynomial scalability**:
1. Restricts polyhedral constraints to at most **one upper linear inequality** and **one lower linear inequality** per neuron, strictly referencing preceding neurons.
2. Maintains auxiliary **concrete bounding intervals $[l_i, u_i]$** for every variable, satisfying the domain invariant $\gamma_n(a) \subseteq \prod_{i=1}^n [l_i, u_i]$.
3. Derives concrete bounds via **recursive back-substitution**, expanding relational constraints backward through layers until terminating at the input region.
4. Introduces an **area-minimization selection rule** for crossing ReLUs, selecting between $x_i \ge 0$ and $x_i \ge x_j$ to minimize relaxation error.
5. Extends formal verification to **geometric rotations with linear interpolation** using **trace partitioning**.

---

## 2. Threat Models & Verification Objectives

### 2.1 $L_\infty$-Norm Adversarial Ball
Given a trained classifier $N: \mathbb{R}^m \to \mathbb{R}^r$ and an original input image $\bar{x} \in \mathbb{R}^m$ classified as true class $k$ ($N(\bar{x})_k > N(\bar{x})_j \; \forall j \ne k$), the $L_\infty$-norm ball with perturbation radius $\epsilon > 0$ defines the input adversarial region:
$$X = \prod_{i=1}^m [l_i, u_i], \quad \text{where } l_i = \max(0, \bar{x}_i - \epsilon), \; u_i = \min(1, \bar{x}_i + \epsilon)$$

**Verification Objective:** Prove that for *every* possible input $x \in X$:
$$\forall x \in X, \quad \forall j \ne k: \quad N(x)_k - N(x)_j > 0$$

### 2.2 Image Rotation Threat Model
Given an original image $I \in [0, 1]^{m \times n}$, the adversary can rotate $I$ by any angle $\theta \in [\alpha, \beta]$ (where $[\alpha, \beta] \subseteq [-\pi, \pi]$), optionally combined with an $L_\infty$ perturbation $\epsilon$. Rotated pixels are calculated via **bilinear interpolation** (Algorithm 1 in the paper).

---

## 3. The DeepPoly Abstract Domain ($\mathcal{A}_n$)

Let the neural network be represented as a straight-line sequence of assignments over $n$ variables $x_1, \dots, x_n$ (ordered topologically, where inputs are $x_1, \dots, x_m$).

An abstract element $a \in \mathcal{A}_n$ is a 4-tuple:
$$a = \langle a^\le, a^\ge, l, u \rangle$$

### 3.1 Relational Polyhedral Constraints
For each variable $x_i$ ($i \in [n]$):
* **Lower Symbolic Constraint $a_i^\le$:**
  $$a_i^\le(x) = v_i^\le + \sum_{j \in [i-1]} w_{i,j}^\le \cdot x_j, \quad v_i^\le \in \mathbb{R} \cup \{-\infty, +\infty\}, \; w_i^\le \in \mathbb{R}^{i-1}$$
* **Upper Symbolic Constraint $a_i^\ge$:**
  $$a_i^\ge(x) = v_i^\ge + \sum_{j \in [i-1]} w_{i,j}^\ge \cdot x_j, \quad v_i^\ge \in \mathbb{R} \cup \{-\infty, +\infty\}, \; w_i^\ge \in \mathbb{R}^{i-1}$$

Crucially, $w_{i,j} = 0$ for all $j \ge i$. A variable can only reference prior variables in the execution order.

### 3.2 Concrete Bounding Intervals
For each variable $x_i$, concrete lower bound $l_i$ and upper bound $u_i$ are maintained:
$$l, u \in (\mathbb{R} \cup \{-\infty, +\infty\})^n$$

### 3.3 Concretization & Domain Invariant
* **Concretization Function $\gamma_n(a)$:**
  $$\gamma_n(a) = \left\{ x \in \mathbb{R}^n \;\middle|\; \forall i \in [n]: \; a_i^\le(x) \le x_i \wedge x_i \le a_i^\ge(x) \right\}$$
* **Fundamental Domain Invariant:**
  $$\gamma_n(a) \subseteq \prod_{i \in [n]} [l_i, u_i]$$
  Every abstract element maintains concrete lower and upper bounds that soundly over-approximate its symbolic polyhedral constraints.

---

## 4. Abstract Transformers

### 4.1 Affine Transformation Layer
For an affine assignment $x_i \leftarrow v + \sum_{j \in [i-1]} w_j x_j$:
* **Symbolic Constraints (Exact):**
  $$a_i^\le(x) = v + \sum_{j \in [i-1]} w_j x_j, \quad a_i^\ge(x) = v + \sum_{j \in [i-1]} w_j x_j$$
* **Concrete Bounds Computation via Back-Substitution:**
  To compute $l_i$ and $u_i$, we cannot simply plug in concrete intervals $[l_j, u_j]$ because correlations between previous variables would be lost. Instead, DeepPoly uses recursive back-substitution.

#### Back-Substitution Algorithm:
To find the lower bound $l_i$:
1. Start with the initial linear form: $b_1(x) = a_i^\le(x) = v' + \sum_{j=1}^k w_j' x_j$.
2. In each substitution step $s$, replace each non-input variable $x_j$ using its symbolic bounds:
   $$b_{s+1}(x) = v' + \sum_{j \in [k]} \left( \max(0, w_j') \cdot a_j^\le(x) + \min(w_j', 0) \cdot a_j^\ge(x) \right)$$
   * If $w_j' \ge 0$: replace $x_j$ by its lower symbolic bound $a_j^\le(x)$ (since positive weight $\times$ lower bound minimizes the sum).
   * If $w_j' < 0$: replace $x_j$ by its upper symbolic bound $a_j^\ge(x)$ (since negative weight $\times$ upper bound minimizes the sum).
3. Repeat until the expression depends only on input variables $x_1, \dots, x_m$:
   $$b_{final}(x) = v'' + \sum_{p=1}^m w_p'' x_p$$
4. Evaluate concrete lower bound using known input intervals $[l_p, u_p]$:
   $$l_i = v'' + \sum_{p=1}^m \left( \max(0, w_p'') \cdot l_p + \min(0, w_p'') \cdot u_p \right)$$

The upper bound $u_i$ is computed analogously:
$$c_{s+1}(x) = v' + \sum_{j \in [k]} \left( \max(0, w_j') \cdot a_j^\ge(x) + \min(w_j', 0) \cdot a_j^\le(x) \right)$$
$$u_i = v'' + \sum_{p=1}^m \left( \max(0, w_p'') \cdot u_p + \min(0, w_p'') \cdot l_p \right)$$

---

### 4.2 Rectified Linear Unit (ReLU) Transformer
For the assignment $x_i \leftarrow \max(0, x_j)$ where $x_j$ has concrete bounds $[l_j, u_j]$:

#### Case 1: Strictly Inactive ($u_j \le 0$)
The neuron is completely dead.
* $a_i^\le(x) = 0$
* $a_i^\ge(x) = 0$
* $l_i = 0, \quad u_i = 0$
* *Transformation is exact.*

#### Case 2: Strictly Active ($l_j \ge 0$)
The neuron operates purely in the identity regime.
* $a_i^\le(x) = x_j$
* $a_i^\ge(x) = x_j$
* $l_i = l_j, \quad u_i = u_j$
* *Transformation is exact.*

#### Case 3: Crossing Neuron ($l_j < 0 < u_j$)
The neuron crosses zero; non-convexity requires convex relaxation.

```
       xi ^
          |                   / (uj, uj)
          |                  /
          |                 /  Upper Chord:
          |                /   xi = lambda * xj + mu
          |               /
          |    Candidate /
          |    B: xi >= 0
----------+-------------+--------------> xj
       lj |             |      uj
          | Candidate C: xi >= xj
```

* **Upper Bound (Upper Chord):**
  Connects $(l_j, 0)$ and $(u_j, u_j)$:
  $$a_i^\ge(x) = \lambda x_j + \mu, \quad \text{where } \lambda = \frac{u_j}{u_j - l_j}, \quad \mu = \frac{-l_j u_j}{u_j - l_j}$$
* **Lower Bound Selection via Minimum Area Rule:**
  DeepPoly permits only **one** lower bound (to prevent exponential constraint explosion):
  * **Candidate B ($a_i^\le(x) = 0$):**
    Enclosed triangle has vertices $(l_j, 0), (u_j, 0), (u_j, u_j)$.
    $$\text{Area}_b = \frac{1}{2} \cdot u_j \cdot (u_j - l_j), \quad l_i = 0, \; u_i = u_j$$
  * **Candidate C ($a_i^\le(x) = x_j$):**
    Enclosed triangle has vertices $(l_j, l_j), (l_j, 0), (u_j, u_j)$.
    $$\text{Area}_c = \frac{1}{2} \cdot (-l_j) \cdot (u_j - l_j), \quad l_i = l_j, \; u_i = u_j$$
  * **Decision Criterion:**
    $$\Delta \text{Area} = \text{Area}_b - \text{Area}_c = \frac{1}{2}(u_j + l_j)(u_j - l_j)$$
    * If $u_j \le -l_j$ (i.e. $u_j \le |l_j|$): **Choose Candidate B** ($a_i^\le(x) = 0, l_i = 0$).
    * If $u_j > -l_j$ (i.e. $u_j > |l_j|$): **Choose Candidate C** ($a_i^\le(x) = x_j, l_i = l_j$).

---

### 4.3 Sigmoid & Tanh Transformers
Let $g \in \{\sigma, \tanh\}$. Because $g'(x) > 0$ everywhere, $g''(x) \ge 0$ for $x \le 0$ (convex), and $g''(x) \le 0$ for $x \ge 0$ (concave):
* Let secant slope $\lambda = \frac{g(u_j) - g(l_j)}{u_j - l_j}$.
* Let tangent slope $\lambda' = \min(g'(l_j), g'(u_j))$.
* **Lower Bound:**
  * If $0 < l_j$: $a_i^\le(x) = g(l_j) + \lambda(x_j - l_j)$.
  * Else: $a_i^\le(x) = g(l_j) + \lambda'(x_j - l_j)$.
* **Upper Bound:**
  * If $u_j \le 0$: $a_i^\ge(x) = g(u_j) + \lambda(x_j - u_j)$.
  * Else: $a_i^\ge(x) = g(u_j) + \lambda'(x_j - u_j)$.
* Concrete bounds: $l_i = g(l_j), \; u_i = g(u_j)$.

---

### 4.4 MaxPool Transformer
For $x_i \leftarrow \max_{j \in J} x_j$:
* If there exists $k \in J$ such that $u_j < l_k$ for all $j \ne k$:
  * $x_k$ strictly dominates all others: $a_i^\le(x) = a_i^\ge(x) = x_k, \; l_i = l_k, \; u_i = u_k$.
* Otherwise:
  * Select $k = \arg\max_{j \in J} l_j$.
  * Lower bound: $a_i^\le(x) = x_k, \quad l_i = l_k$.
  * Upper bound: $a_i^\ge(x) = u_i = \max_{j \in J} u_j$.

---

## 5. Walkthrough of the Paper Running Example (Fig. 2 & 3)

### Network Specification:
* Inputs: $x_1, x_2 \in [-1, 1]$.
* Layer 1 (Affine + ReLU):
  $$x_3 = x_1 + x_2, \quad x_4 = x_1 - x_2$$
  $$x_5 = \max(0, x_3), \quad x_6 = \max(0, x_4)$$
* Layer 2 (Affine + ReLU):
  $$x_7 = x_5 + x_6, \quad x_8 = x_5 - x_6$$
  $$x_9 = \max(0, x_7), \quad x_{10} = \max(0, x_8)$$
* Layer 3 (Output Affine):
  $$x_{11} = x_9 + x_{10} + 1, \quad x_{12} = x_{10}$$
* Robustness Specification: Prove Class 1 dominates ($x_{11} > x_{12}$ for all inputs in $[-1, 1]^2$).

### Step-by-Step Execution Trace:
1. **Input Layer:**
   * $a_1^\le = a_2^\le = -1, \; a_1^\ge = a_2^\ge = 1$.
   * $l_1 = l_2 = -1, \; u_1 = u_2 = 1$.
2. **Layer 1 Affine ($x_3, x_4$):**
   * $x_3 = x_1 + x_2 \implies l_3 = (-1) + (-1) = -2, \; u_3 = 1 + 1 = 2$.
   * $x_4 = x_1 - x_2 \implies l_4 = (-1) - 1 = -2, \; u_4 = 1 - (-1) = 2$.
3. **Layer 1 ReLU ($x_5, x_6$):**
   * For $x_3 \in [-2, 2]$: Crossing. $\lambda = \frac{2}{2 - (-2)} = 0.5, \; \mu = \frac{-(-2)(2)}{4} = 1$.
     Upper chord: $x_5 \le 0.5 x_3 + 1$.
     Lower bound: Area$_b = \frac{1}{2}(2)(4) = 4$; Area$_c = \frac{1}{2}(2)(4) = 4$. Tied ($u_3 = -l_3$).
     DeepPoly chooses Candidate B: $0 \le x_5 \le 0.5 x_3 + 1, \; l_5 = 0, u_5 = 2$.
   * For $x_4 \in [-2, 2]$: Identical. $0 \le x_6 \le 0.5 x_4 + 1, \; l_6 = 0, u_6 = 2$.
4. **Layer 2 Affine ($x_7, x_8$):**
   * $x_7 = x_5 + x_6, \; x_8 = x_5 - x_6$.
   * **Back-substitution for $x_7$:**
     * $x_7 \le x_5 + x_6 \le (0.5 x_3 + 1) + (0.5 x_4 + 1) = 0.5 x_3 + 0.5 x_4 + 2$.
     * Replace $x_3, x_4$: $0.5(x_1 + x_2) + 0.5(x_1 - x_2) + 2 = x_1 + 2$.
     * Evaluating with $x_1 \in [-1, 1]$: $u_7 = 1 + 2 = 3$.
     * Lower bound: $x_7 \ge 0 + 0 = 0 \implies l_7 = 0$.
     * Result: $[l_7, u_7] = [0, 3]$. *(Note: Naive interval substitution would give $[0, 2] + [0, 2] = [0, 4]$, strictly looser!)*
   * **Back-substitution for $x_8$:**
     * $x_8 \le x_5 - x_6 \le (0.5 x_3 + 1) - 0 = 0.5(x_1 + x_2) + 1 \implies u_8 = 0.5(1 + 1) + 1 = 2$.
     * $x_8 \ge 0 - (0.5 x_4 + 1) = -0.5(x_1 - x_2) - 1 \implies l_8 = -0.5(1 - (-1)) - 1 = -2$.
     * Result: $[l_8, u_8] = [-2, 2]$.
5. **Layer 2 ReLU ($x_9, x_{10}$):**
   * For $x_7 \in [0, 3]$: $l_7 \ge 0 \implies$ Strictly Active (Exact!).
     $x_9 = x_7, \; l_9 = 0, \; u_9 = 3$.
   * For $x_8 \in [-2, 2]$: Crossing. Tied areas. Candidate B chosen:
     $0 \le x_{10} \le 0.5 x_8 + 1, \; l_{10} = 0, \; u_{10} = 2$.
6. **Output Layer Affine ($x_{11}, x_{12}$):**
   * $x_{11} = x_9 + x_{10} + 1, \quad x_{12} = x_{10}$.
   * Back-substitution yields: $[l_{11}, u_{11}] = [1, 5.5], \quad [l_{12}, u_{12}] = [0, 2]$.
7. **Robustness Certification Variable ($x_{13} = x_{11} - x_{12}$):**
   * Naive interval subtraction: $[1, 5.5] - [0, 2] = [-1, 5.5]$ (cannot prove $> 0$).
   * DeepPoly creates symbolic difference:
     $$x_{13} = (x_9 + x_{10} + 1) - x_{10} = x_9 + 1 = x_7 + 1$$
   * Back-substituting $x_7 \ge x_5 + x_6 \ge 0$:
     $$x_{13} \ge 0 + 1 = 1.0 \implies l_{13} = 1.0, \; u_{13} = 4.0$$
   * **Conclusion:** Because $l_{13} = 1.0 > 0$, it is mathematically proven that $x_{11} > x_{12}$ for **all** inputs in $[-1, 1]^2$. **Robustness Certified!**

---

## 6. Rotation Robustness via Trace Partitioning (Section 5)

When verifying robustness against rotation angles $\theta \in [\alpha, \beta]$:
1. **Algorithm 1 (Bilinear Grid Interpolation):** Maps each target pixel $(i, j)$ back to rotated coordinates $(x', y')$ and assigns pixel intensity as a distance-weighted convex combination of neighboring pixels.
2. **Interval Explosion:** Directly propagating an interval $[\alpha, \beta]$ with span $> 5^\circ$ through the non-linear trigonometric functions causes massive over-approximation; the bounding box degenerates and verification fails.
3. **Trace Partitioning (Batching Strategy):**
   * Divide $[\alpha, \beta]$ into $N$ batches (e.g. $N = 220$).
   * Subdivide each batch into $M$ sub-intervals (e.g. $M = 300$).
   * Compute tight interval bounding boxes $X'_1, \dots, X'_N$ for each batch.
   * Run DeepPoly independently on each batch box.
   * If every batch is certified, the entire continuous rotation interval $[\alpha, \beta]$ is certified.

---

## 7. Comparative Summary: DeepPoly vs. State of the Art

| Dimension | IBP (Intervals) | Zonotopes (DeepZ / AI2) | DeepPoly (POPL '19) | Complete (MILP / Reluplex) |
| :--- | :--- | :--- | :--- | :--- |
| **Constraint Shape** | Axis-aligned boxes | Centered symmetric polytopes | Upper & Lower linear forms + Box | Arbitrary polyhedra / disjunctions |
| **Constraint Count** | $2n$ | $O(n \cdot \text{noise})$ | Exactly $2n$ | Exponential $O(2^n)$ |
| **ReLU Precision** | Very loose (0 on $[-l, u]$) | Symmetric loss on asymmetric ReLU | Tighter (Area-minimizing asymmetric choice) | Exact |
| **Scalability** | $> 100\text{k}$ neurons | Up to $50\text{k}$ neurons | Up to $100\text{k}$ neurons | $< 500$ neurons |
| **Soundness** | Sound | Sound | Sound (including FP arithmetic) | Often unsound in FP |
