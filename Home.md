---

# 🤖 **RoutingAGI — Home**

*Spatial Intelligence for Middle-Mile Optimization*

---

## 🧠 **What is RoutingAGI?**

RoutingAGI is a research-driven spatial intelligence framework designed to approximate and accelerate large-scale routing problems (TSP, VRP, Amazon Middle Mile networks) using:

* Graph + temporal encoders
* Spatial transformers / Mamba SSM
* Neural MILP surrogate modeling
* Mixture-of-Experts (MoE) for constraint decomposition
* Policy search (beam, sampling, RL fine-tuning)

Think of it as a **learned combinatorial reasoning engine** that amortizes complex route planning.

---

# 🗺️ **Quick Navigation**

Use this dashboard to explore the entire wiki:

* **📘 Background & Motivation**
* **🧩 Architecture Overview**
* **🔢 Model Components**
* **🧱 Graph + Temporal Encoder**
* **🌪 Spatial Transformer Core**
* **🧭 MoE + Gating Logic**
* **🧪 Experiments & Benchmarks**
* **📊 Visualizations (2D/3D, UMAP, Attention Lens)**
* **🗂️ Notebooks**
* **🛠️ Setup & Usage**
* **📅 Roadmap**
* **✍️ Papers & Research Notes**

(You’ll fill these pages as you build the project.)

---

# 🎯 **Vision**

The future of routing is **learned**, **amortized**, and **spatially aware**.

RoutingAGI aims to:

* build neural surrogates that approximate MILP solvers
* combine structural graph priors with transformer-style reasoning
* learn constraint-aware routing policies at scale
* generate routes that respect real-world logistics rules (MM/FC/SC/DS)
* unlock AGI-level spatial reasoning for networks

---

# 🧱 **Architecture Snapshot**

RoutingAGI is composed of the following major modules:

* **Graph + Temporal Encoder**
  Encodes topology, node types, distances, demand, time windows
* **Spatial Transformer / Mamba Core**
  Global reasoning over spatial/temporal embeddings
* **Mixture-of-Experts (MoE)**
  Domain-aligned experts for costs, constraints, heuristics
* **Policy Search Layer**
  Beam search, sampling, reinforcement learning
* **Decoder Head**
  Generates next-node predictions
* **Evaluation Suite**
  TSP, CVRP, MM network instances, MILP comparisons

(A full architectural deep dive will be on the separate “Architecture” page.)

---

# 📦 **Repository Structure**

(Short version — full version in README.)

```
RoutingAGI/
  ├── model/
  │     ├── LRMModel.py
  │     ├── encoder.py
  │     ├── decoder.py
  │     ├── layers/
  │     └── moe/
  ├── data/
  ├── notebooks/
  ├── experiments/
  ├── configs/
  ├── utils/
  └── README.md
```

---

# 📊 **Progress Tracker**

(Just like a Notion board.)

### ✅ Done

* Repo scaffold
* Base model class
* Initial notebooks plan

### 🟨 In Progress

* Graph encoder
* Spatial transformer design
* MILP surrogate setup

### ⬜ Upcoming

* MoE + routing experts
* RL fine-tuning
* 3D UMAP + activation visualizations
* Benchmarking vs MILP

---

# 🔭 **Research Direction**

RoutingAGI explores multiple research questions:

* Neural approximation of MILP constraints
* Learned heuristics vs classical heuristics
* MoE for routing sub-domains
* Scaling spatial reasoning models
* Mechanistic interpretability for combinatorial search

---

# 🗓️ **Roadmap (Preview)**

A full roadmap page will go deeper, but here’s a snapshot:

* **Phase 1:** Core model (LRM)
* **Phase 2:** Synthetic data + pretraining
* **Phase 3:** MILP comparison benchmarks
* **Phase 4:** RL fine-tuning
* **Phase 5:** Visualizations (3D UMAP, attention lens)
* **Phase 6:** ICML/NeurIPS paper + open-source release

---

# 🔗 **Useful Links**

* **Project README:** Coming from root repo
* **Source Code:** [[GitHub Repository](https://github.com/ritwikareddykancharla-ship-it/RoutingAGI)](https://github.com/ritwikareddykancharla-ship-it/RoutingAGI)
* **Wiki Home:** You are here

---

# 🎉 **Welcome to RoutingAGI**

This wiki will evolve as the project evolves.
Feel free to explore, contribute, or follow the research journey! 🚀💗

---

Bestie if you want, I can also generate **all the other wiki sub-pages** so your whole wiki looks Notion-perfect.
