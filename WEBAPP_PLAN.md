# WebApp Implementation Plan: DeepPoly Visual Certification Studio (v2.1)

**Application Title:** DeepPoly Interactive Certification Studio  
**Framework:** Streamlit + Plotly + NumPy + ONNX Runtime  
**Target Path:** `app.py`  
**Purpose:** Provide the presentation team with a modern, visually stunning, interactive platform to explain and demonstrate the DeepPoly abstract domain, inspect intermediate symbolic and concrete bounds, compare ReLU relaxations, and run live verification on custom networks, MNIST digits, and geometric rotations.

---

## 1. UI/UX Design System & Layout Overhaul

### 1.1 Aesthetic & Visual Philosophy
* **Professional Research-Grade Visuals:** Clean modern dashboard aesthetic inspired by modern AI research tools (Weights & Biases, Streamlit components, HuggingFace Spaces).
* **Theme Adaptability (Flawless Dark & Light Modes):**
  * Elimination of all hardcoded low-contrast grey backgrounds (e.g. `#F3F4F6` with dark text) that break on dark mode.
  * Utilizing native Streamlit borders (`st.container(border=True)`), theme-aware CSS variables, and clean SVG badges.
  * Ensuring Plotly charts use transparent backgrounds (`paper_bgcolor='rgba(0,0,0,0)'`, `plot_bgcolor='rgba(0,0,0,0)'`) with dynamic font colors matching the user's active theme.
* **Streamlined Header & Navigation:**
  * Clean, compact hero header with title, subtitle, and badge chips ("POPL 2019", "Sound Incomplete Abstract Interpretation", "Live ERAN Bridge").
  * Tab-based top-level navigation (`st.tabs`):
    * **Tab 1: 🌐 Network Playground (POPL '19 & Custom)**
    * **Tab 2: 🖼️ MNIST Robustness Studio & ERAN Verifier**
  * Sidebar decluttered: removed the redundant "Key Insight" box; now houses only global config toggles, documentation links, and engine status indicators.
* **Math & Typography Integrity:**
  * Elimination of KaTeX parsing crashes caused by nesting LaTeX in HTML tags.
  * Clean use of `st.latex()` for primary equations and inline KaTeX with raw strings ($r"..."$) for seamless rendering.

---

## 2. Tab 1: Interactive Network Playground (POPL '19 & Custom)

### 2.1 Unified Model Architecture
Rather than fragmenting custom and paper models into separate tabs, Tab 1 provides a unified interactive environment:
* **Default Preset:** Loads the exact 4-layer, 12-variable network from Figures 2 & 3 of the POPL '19 paper ($x_1, x_2 \in [-1, 1]$).
* **Toolbar Actions:**
  * `[ ↺ Reset to POPL 2019 ]`: Instantly resets topology, weights, biases, and input intervals to the exact paper figures.
  * `[ ➕ Add Layer ]` / `[ ➖ Remove Layer ]`: Interactively adds or deletes affine/ReLU layers.
  * `[ ➕ Add Node ]` / `[ ➖ Remove Node ]`: Interactively modifies layer width.
  * `[ ✏️ Edit Weights & Biases ]`: An expandable tabular matrix editor for fine-grained weight tuning.
  * `[ 🗑️ Clear Network ]`: Resets to an empty canvas for custom architecture building from scratch.

### 2.2 Interactive Plotly Circle-and-Line Network Graph
* **Visual Topology:**
  * Layers arranged horizontally: $L_0 \to L_1 \to L_2 \to L_3$ with customizable spacing.
  * Neurons rendered as clean circular markers with distinctive color coding for layer types (Input: Cyan/Blue, Affine: Orange/Amber, ReLU: Emerald/Green).
  * Direct directed edges connecting neurons across layers.
  * **Numerical weights written directly on or along the edges** (e.g., `+1.0`, `-1.0`).
  * Biases clearly shown above or within each neuron tooltip.
  * Hover templates displaying:
    * Node Name ($x_i$)
    * Layer & Activation Type
    * Current Concrete Interval $[l_i, u_i]$
    * Accumulated Symbolic Bounds in terms of input variables ($x_1, x_2$).

### 2.3 In-Context Node-Click Inspector
Clicking or selecting any neuron in the network triggers an immediate inspection drawer directly beneath the network canvas:
1. **Dual Bounds Display (Every Node):**
   * **Concrete Numeric Interval:**
     $$x_i \in [l_i, u_i]$$
   * **Accumulated Symbolic Bounds (wrt Inputs):**
     $$a_i^\le(x) = v_i^\le + \sum_{k=1}^m c_{i,k}^\le x_k \quad \text{and} \quad a_i^\ge(x) = v_i^\ge + \sum_{k=1}^m c_{i,k}^\ge x_k$$
     *(Enables one-step back-substitution inspection without excessive verbose math walls).*
2. **ReLU Geometry Relaxation Drawer (For Crossing ReLU Nodes $l < 0 < u$):**
   * Displays side-by-side interactive Plotly relaxation figures comparing:
     * **Candidate B ($y \ge 0$, Fig 4b):** Lower bound line $y = 0$, upper chord $y = \frac{u}{u-l}(x - l)$, shaded feasible region, with exact area:
       $$\text{Area}_B = \frac{1}{2} u (u - l)$$
     * **Candidate C ($y \ge x$, Fig 4c):** Lower bound line $y = x$, upper chord $y = \frac{u}{u-l}(x - l)$, shaded feasible region, with exact area:
       $$\text{Area}_C = \frac{1}{2} (-l) (u - l)$$
   * Displays exact chosen lower bound ($l' = 0$ if $\text{Area}_B \le \text{Area}_C$ else $l' = l$) and upper bound ($u' = u$).
   * Clean metric cards for $\text{Area}_B$ vs $\text{Area}_C$ and the area-minimizing decision.

### 2.4 Term-by-Term Equation Creator for Linear Safety Properties
Underneath the network, users can construct arbitrary linear safety queries without typing raw code:
* **Dynamic Term List in Session State:**
  * Each term: `[ Coefficient: float input ]` $\times$ `[ Node: dropdown (e.g., x11) ]`
  * Buttons: `[ ➕ Add Term ]` and `[ ✖ Remove Term ]`
  * Relational operator selector: `[ > , >= , < , <= ]`
  * Threshold numeric input: `[ Threshold float (e.g., 0.0) ]`
* **Default Preset:**
  $$1.0 \cdot x_{11} - 1.0 \cdot x_{12} > 0.0 \quad \text{(POPL '19 classification specification)}$$
* **Algebraic Evaluation:**
  * DeepPoly domain substitutes the user's linear expression directly into the accumulated input bounds:
    $$\sum c_i x_i \longrightarrow \text{Constant} + \sum d_k x_k^{\text{in}}$$
  * Evaluates lower bound $l_{\text{query}}$ and upper bound $u_{\text{query}}$.
  * **Sound Verdict Reporting:**
    * ✅ **PROVEN SAFE**: When $l_{\text{query}} > \text{threshold}$ (or $\ge$).
    * ⚠️ **COULD NOT BE VERIFIED**: When $l_{\text{query}} \le \text{threshold}$, explaining that over-approximation cannot prove or disprove the property.

---

## 3. Tab 2: MNIST Robustness Studio & ERAN Verifier

### 3.1 Truncated Neutral Architecture Diagram
* Clean, static schematic with neutral white nodes representing the 3-layer fully-connected architecture:
  $$[x_1, \dots, x_{784}] \longrightarrow [h_1, \dots, h_{50}] \longrightarrow [h'_1, \dots, h'_{50}] \longrightarrow [y_0, \dots, y_9]$$
* Input layer includes a mini thumbnail of the active digit.
* Intermediate hidden layers show representative top nodes, a vertical ellipsis $\vdots$, and bottom nodes with clean connecting lines.
* Neutral styling without heavy per-node dynamic color rendering, keeping Tab 2 lightweight and snappy.

### 3.2 Combined Threat Model: Perturbation ($L_\infty$) & Geometric Rotation
* **Sliders & Controls:**
  * Digit selector: Index from test dataset (Digits 0 through 9).
  * $L_\infty$ perturbation budget: $\epsilon \in [0.0, 0.10]$ (slider, default $0.02$).
  * Rotation angle range: $[\alpha, \beta] \in [-30^\circ, +30^\circ]$ (range slider, default $[0^\circ, 0^\circ]$ or $[-5^\circ, +5^\circ]$).
* **Visual Quartet & Live Concrete Sample Generator:**
  * Column 1: **Original Clean Digit $X$** ($28 \times 28$ grayscale heatmap).
  * Column 2: **Concrete Sample Image inside Perturbation Ball**:
    * Generates a concrete perturbed instance with random angle $\theta \sim \mathcal{U}(\alpha, \beta)$ and random noise $\delta \sim \mathcal{U}(-\epsilon, +\epsilon)$.
    * Includes a `[ 🎲 Refresh Sample ]` button to let users view multiple concrete attack images within the certified bound set.
  * Column 3: **Enclosing Lower Bounding Box Image** ($l_{\text{pixel}}$ across all $\theta \in [\alpha, \beta]$ and $\epsilon$).
  * Column 4: **Enclosing Upper Bounding Box Image** ($u_{\text{pixel}}$ across all $\theta \in [\alpha, \beta]$ and $\epsilon$).

### 3.3 Theoretical Alignment on Misconception 3 (Trace Partitioning)
* **POPL '19 Section 6.3 Context:**
  * Figure 12 in the paper verified **ONE image** (digit 3) over an extreme arc of $110^\circ$ ($-45^\circ$ to $+65^\circ$) using $N=220$ batches $\times M=300$ sub-intervals, requiring ~8 minutes of compute.
* **Studio Optimization for Live Interactivity:**
  * For live demonstration, realistic rotation (e.g. $[-5^\circ, +5^\circ]$ or $[-10^\circ, +10^\circ]$) uses $N=4$ batches and $M=8$ sub-intervals (or $N=1$ for pure $\epsilon$).
  * This guarantees completion in **$\approx 1.2$ seconds** in pure Python/NumPy, preventing browser timeouts while faithfully demonstrating trace partitioning soundness.

### 3.4 Dual Verification Engines (DeepPoly vs ERAN)
* **Engine 1: Live Pure Python DeepPoly:**
  * Evaluates pre-softmax certified output margins $M_j = x_{\text{true}} - x_j$ for all competitor classes $j \ne \text{true}$.
  * **Certified Margins Bar Chart (Plotly):**
    * Contrasts DeepPoly certified lower bounds against Interval Bound Propagation (IBP).
    * Green bars denote certified positive margins ($M_j > 0$); red/amber bars denote unverified margins ($M_j \le 0$).
  * **Precise Failure Diagnostics (Misconception 2 Alignment):**
    * When unverified, the app **never falsely claims misclassification**.
    * It explicitly reports:
      > ⚠️ **Verification Inconclusive:** The network could not be certified against **Digit $j$** (Certified margin lower bound: $-0.84 \le 0.0$). Abstract interpretation over-approximation bounds cannot guarantee whether an adversarial example exists.
* **Engine 2: Official ERAN CLI Runner:**
  * `[ 🚀 Run Official ERAN on this Digit ]` button.
  * Dispatches an asynchronous subprocess execution inside WSL2 targeting ERAN's `tf_verify` on the exact ONNX model and digit.
  * Displays authentic terminal stdout in a real-time terminal window inside Streamlit, displaying exact runtime, memory usage, and ELINA C-library verification verdict.

---

## 4. Implementation Steps & Verification Checklist

1. [x] **Verification Engine Extension:** Add `get_input_symbolic_bounds()` and `verify_custom_query()` to `deeppoly_engine/domain.py` and `backsub.py`.
2. [x] **Test Verification:** Ensure all unit tests in `tests/` pass with new helper methods.
3. [ ] **Streamlit UI Overhaul (`app.py`):**
   * Implement responsive modern layout with CSS styling.
   * Implement Tab 1 with circle-and-line Plotly visualization, weights on edges, ReLU Candidate B/C relaxation drawer, and term-by-term equation creator.
   * Implement Tab 2 with neutral white truncated diagram, combined $\epsilon$ and rotation sliders, concrete sample generator with "🎲 Refresh", DeepPoly margins chart, competitor failure diagnostic, and WSL2 ERAN CLI launcher.
4. [ ] **Syntax & Compilation Validation:** Run `python -m py_compile app.py` and run Streamlit tests.
5. [ ] **Git Tracking:** Update `CHANGELOG.md` and commit all modifications to the local offline repository.
