

---

RoutingAGI’s training loop is designed to 
* learn a differentiable world model,
* learn constraint-aware batching and routing decoders, and
* enable latent-space planning during inference.


---

# **1️⃣ Data Preparation**

We generate or load routing instances consisting of:

* Orders (location, demand, SLA, FC ID, availability time)
* FCs and DSs
* Distance matrix / travel-time model
* Vehicle configurations
* Graph topology (edges, lane types)

Each instance becomes a graph:

```
G = {nodes, edges, features}
```

We produce mixed scenarios:

* random graphs
* synthetic Amazon-like FC → DS → customer flows
* SLA-tight vs SLA-loose settings
* high vs low demand
* capacity stress tests

---

# **2️⃣ Graph Encoding**

Feed the graph into the encoder:

```
H = GraphEncoder(G)
g = GlobalGraphContext(H)
```

Where:

* `H ∈ ℝ^{N × d_model}` (node embeddings)
* `g ∈ ℝ^{d_model}` (graph-level embedding)

This provides all contextual information for batching, routing, and the world model.

---

# **3️⃣ Sample or Initialize Plan Latent (z)**

During training:

* We either draw `z ~ N(0, I)`
* Or (optionally) use a diffusion denoiser to generate a warm start
* Or learn an amortized encoder that produces z from the graph

`z` is the *full candidate plan* in latent space.

---

# **4️⃣ Decode z into Batching + Routing**

Use MoE decoders:

### Batching:

```
B = BatchDecoder_MoE(z, g, H)
```

* Output: `B ∈ ℝ^{V × N}`
* Soft probabilities of each order → each vehicle

### Routing:

```
R = RouteDecoder_MoE(z, g, H)
```

* Output: `R ∈ ℝ^{V × T × N}`
* Soft assignment of stops per step

**Soft mask:**
Apply batching mask to routing:

```
R_masked = softmax( R_logits + log(B) )
```

---

# **5️⃣ World Model Rollout (Mamba + MoE Dynamics)**

This is the forward simulation step:

```
h0 = InitState(G)
for t in 1..T:
    a_t = R_masked[:,t,:]    # chosen stop distribution
    h_t = Mamba_MoE(h_{t-1}, a_t, G)
```

Here the world model tracks:

* remaining capacity
* remaining SLA slack
* cumulative time
* feasibility risks
* unserved/served patterns
* illegal edge possibilities

Different MoE experts fire depending on constraint regime.

---

# **6️⃣ Compute Differentiable Constraint Losses**

RoutingAGI’s loss is modular and constraint-aware:

```
L_total =
    L_dist
  + λ_sla   * L_late
  + λ_cap   * L_capacity
  + λ_miss  * L_unserved
  + λ_dup   * L_duplicate
  - λ_util  * L_load_utilization
```

Each loss term can itself be computed via **MoE experts** for richer constraint modeling.

---

# **7️⃣ Backprop Through the Entire Rollout**

We compute gradients through:

* Graph encoder
* Batching decoder
* Routing decoder
* Mamba world model
* MoE gating and experts
* Soft batching mask
* Soft routing
* Constraint losses

Then update model parameters:

```
θ ← θ - η ∇_θ L_total
```

---

# **8️⃣ Optional: Latent Planning Training**

We also train the planner to optimize **z**, not just model weights.

Inner loop (planning):

```
for k in 1..K:
    (B, R) = Decode(z)
    L = RolloutLoss(B, R)
    z ← z - η_plan * ∇_z L
```

Outer loop (model training):

* Ensure gradients from z-updates also teach the model how to **support the planning process**.

This teaches RoutingAGI:

* how to produce decoders that are *easy to optimize*,
* world-model transitions that are *accurate*,
* constraint experts that *guide z in the right direction*.

---

# **9️⃣ Training Schedule**

Typical setup:

* Optimizer: AdamW
* LR warmup, cosine decay
* Mixed precision
* Batch size: 1–8 routing instances
* Rollout length: T = 16–64
* Planning steps per iteration: K = 4–32
* MoE top-2 gating
* Optional gradient accumulation to simulate bigger batch size

---

# **🔟 Evaluate + Visualize**

At the end of each epoch:

* Decode the final `z`
* Run world-model rollout
* Visualize:

  * route graphs
  * batching assignments
  * SLA violations
  * load utilization
  * z-trajectory in UMAP
  * expert-gating patterns
  * constraint circuits

---

# 🎉 **Summary**

> RoutingAGI trains by encoding the graph, generating a latent plan, decoding batching/routing through MoE experts, simulating the plan using a Mamba world model, computing differentiable constraint losses, and backpropagating through the entire rollout. During inference, the system performs latent-space optimization on z to refine plans, enabling world-model-guided routing that generalizes across topologies.

---
