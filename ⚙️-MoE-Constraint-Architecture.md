
---

RoutingAGI uses **Mixture-of-Experts (MoE)** modules to model routing constraints as **modular reasoning circuits**.
Instead of treating constraints as static penalty terms (like MILP or NCO), RoutingAGI internalizes them as *experts* that activate depending on world-state conditions.

This allows the model to dynamically adjust which constraints matter most at each timestep, producing highly adaptive routing behavior.

---

# **1️⃣ Why MoE for Constraints?**

Routing constraints vary depending on:

* Remaining capacity
* Time elapsed
* SLA slack
* Distance to deadlines
* Geographic clusters
* Future feasibility
* Complexity of remaining stops
* Illegal edge risks
* Which FCs/orders are active

A single monolithic FFN can’t specialize properly across these regimes.

MoE gives RoutingAGI:

* specialized constraint handling
* dynamic expert routing
* modular interpretability
* ability to encode “logistics heuristics” as learnable experts
* improved sample efficiency
* better generalization to unseen topologies

---

# **2️⃣ Where MoE Lives in RoutingAGI**

MoE is used in **three separate components**:

## **(A) Plan Decoders (Batching & Routing)**

Experts specialize in different decoders, e.g.:

* packing-heavy expert
* SLA-prioritizing expert
* nearest-neighbor expert
* cluster-first expert
* balanced-load expert
* risk-averse expert

The gating network selects which experts dominate plan generation based on graph context and latent state.

## **(B) World Model (Mamba) Dynamics**

Inside each Mamba layer:

```
h_{t+1} = Σ g_e(h_t) × f_e(h_t, a_t, G)
```

Experts specialize in:

* capacity dynamics
* SLA slack progression
* spatial feasibility
* illegal transitions (DS→FC) detection
* future violation prediction
* backtracking penalty structures

This allows the world model to reflect realistic logistics dynamics.

## **(C) Constraint Loss Functions**

Each constraint loss (capacity, SLA, unserved nodes, etc.) is computed via its own expert:

```
L_total = Σ g_e(h_t) × L_e(h_t, a_t)
```

This gives state-dependent constraint weighting.

---

# **3️⃣ Gating Network**

The gating network determines which experts are active.

Typical setup:

* Input: current world state `h_t` + global context `g`
* Output: expert weights `g_e`
* Routing: top-2 gating (like Switch/DeepSpeed MoE)

Behavior:

* High load → capacity experts dominate
* Tight SLA → deadline experts dominate
* Many unvisited nodes → spatial experts dominate
* Near end of route → risk-aware experts dominate
* Order clusters detected → cluster experts dominate

This dynamic behavior is a core innovation of RoutingAGI.

---

# **4️⃣ Expert Types**

Here are the recommended experts for RoutingAGI (v1):

### **Batching Experts**

1. Capacity-dominant batching
2. SLA-aware batching
3. Cluster-first grouping
4. Balanced-load grouping

### **Routing Experts**

5. Tight-SLA-first navigation
6. Nearest-neighbor prioritization
7. Cluster-follow-through
8. Risk-averse spatial planning

### **World-Model Experts**

9. Capacity tracking dynamics
10. SLA slack decay model
11. Illegal edge prevention
12. Feasibility horizon prediction
13. Detour cost awareness

### **Loss Experts**

14. Hard capacity penalty expert
15. Soft-capacity smoothing expert
16. Hard SLA violation expert
17. Future-risk estimation expert
18. Load-utilization reward expert
19. Duplicate-penalty expert

You can scale to 32+ experts if training on TPUs.

---

# **5️⃣ Mathematical Formulation**

### **World Model (MoE Mamba Layer)**

[
h_{t+1} = \sum_{e=1}^E g_e(h_t) , f_e(h_t, a_t, G)
]

Where:

* `h_t` = hidden world state
* `a_t` = soft action / routed stop distribution
* `f_e` = expert functions (FFNs / recurrent transitions)
* `g_e` = gating probabilities

---

### **Decoder MoE**

[
B = \sum_e g_e(z, g), D^B_e(z, G)
]

[
R = \sum_e g_e(z, g), D^R_e(z, G)
]

Each decoder expert produces logits for batching or routing.

---

### **Loss MoE**

[
\mathcal{L}(z) =
\sum_e g_e(h_t)
\left[
\mathcal{L}^e_{\text{dist}}
+
\mathcal{L}^e_{\text{cap}}
+
\mathcal{L}^e_{\text{SLA}}
+
\mathcal{L}^e_{\text{illegal}}
+
\cdots
\right]
]

This gives **state-dependent emphasis** on constraints.

---

# **6️⃣ Interpretability Benefits**

MoE makes mechanistic interpretability EASY:

* You can track which expert fired when
* Visualize gating weights over time
* See which constraints dominated at each route step
* Identify “constraint circuits”
* Map experts to real logistics heuristics

Examples:

* If Expert 5 fires when SLA slack is low → it’s the SLA expert
* If Expert 10 fires only near route end → it’s a feasibility-risk expert

This is perfect for the **RoutingAGI Interpretability paper**.

---

# **7️⃣ Implementation Notes**

* Use **top-2 gating**
* Load-balance loss to avoid expert collapse
* Optional: hierarchical MoE (tree of constraint families)
* Optional: shared FFN trunk + expert residuals
* Use BF16 for large MoE models

---

# **8️⃣ Why This Is New**

Traditional CO:

* treats constraints as hard rules or static penalties
* no dynamic weighting
* no expert specialization
* no learned constraint circuits
* no world-model-based constraint propagation

RoutingAGI:

* constraints live *inside* the model
* dynamic constraint emphasis
* experts specialize automatically
* world model simulates future constraint interactions
* latent space updates guided by MoE constraint signals

This is fundamentally new.

---
