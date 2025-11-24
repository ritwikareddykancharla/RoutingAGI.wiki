---

# 📘 1. Problem Setting

Large-scale routing and transportation optimization problems form the computational core of modern logistics networks. These systems must solve variants of the Traveling Salesman Problem (TSP), Capacitated Vehicle Routing Problem (CVRP), Pickup-and-Delivery Problems (PDP), and multi-stage network flow models—often formulated as **Mixed Integer Linear Programs (MILP)** [1][2][3].

However, real-world routing—especially **Middle Mile transportation** (FC ↔ SC ↔ DS)—operates under substantially more complex conditions:

* heterogeneous node types
* varying vehicle and facility capacities
* time-window and cutoff constraints
* evolving network topologies
* stochastic travel times
* rolling-horizon decision cycles

This results in **high-dimensional spatiotemporal decision-making**, for which classical optimization is often infeasible at scale.

---

# ⚙️ 2. Limitations of Classical Solvers

## 2.1 MILP

Industrial solvers such as **Gurobi**, **CPLEX**, and **SCIP** provide exact or near-exact solutions but suffer from:

* superlinear scaling with graph size
* exponential constraint interactions
* no amortization
* sensitivity to formulation
* difficulty with stochasticity

Thus, solving large middle-mile instances with MILP becomes computationally prohibitive [1][3].

---

# 🔧 3. Limitations of Heuristic & Metaheuristic Algorithms

Heuristics such as **local search**, **tabu search**, **LKH**, **simulated annealing**, and **genetic algorithms** are widely deployed [2].

However, they exhibit:

* weak generalization across networks
* reliance on expert-tuned heuristics
* hyperparameter sensitivity
* no cross-instance learning
* degraded performance under multi-constraint routing

They operate as **static handcrafted policies**, not adaptive models.

---

# 🤖 4. Neural Combinatorial Optimization: Promise & Gaps

Neural Combinatorial Optimization (NCO) models—including **Pointer Networks**, **Attention Models**, **Graphormer**, **NeuroLKH**, and RL-based routing policies—show that neural models can learn routing heuristics [4][5][6][7].

But limitations remain:

* trained on small synthetic problems (TSP20–100)
* cannot handle heterogeneous nodes or real constraints
* fragile scaling behavior
* poor out-of-distribution generalization
* reliance on RL or MILP-generated labels
* limited interpretability

NCO demonstrates feasibility, but not readiness for industrial-scale routing.

---

# 🧩 5. Graph Neural Networks: Strengths & Constraints

GNN-based approaches (GCN, GAT, MPNN, Graphormer) provide strong structural reasoning but still suffer from:

* difficulty modeling long-range dependencies
* oversmoothing under deep message passing
* ad-hoc integration of temporal features
* limited scalability to >1k nodes
* insufficient sequential reasoning for route generation

GNNs are strong **encoders**, but weak **planners** [8][9][10].

---

# 🧠 6. The Emerging Opportunity: Spatial Models + MoE

Transformers and state-space models (e.g., **Mamba**) provide high-capacity global reasoning.
Mixture-of-Experts (MoE) architectures provide **domain specialization** [14][15][16].

Yet, for routing:

* no architecture unifies graph priors + spatial modeling + decoding
* MoE has not been systematically applied to feasibility/cost modeling
* SSMs are underexplored for combinatorial planning

This opens the opportunity for **neural spatial routing architectures**.

---

# 🚀 7. Motivation for RoutingAGI

RoutingAGI integrates:

## 7.1 Graph + Temporal Encoders

Capture topology, road distances, facility types, time-window features, and dynamic signals.

## 7.2 Spatial Transformers & State-Space Models

Model long-range spatiotemporal dependencies [12][13].

## 7.3 Neural MILP Surrogate

Approximate feasibility and cost landscapes learned from routing data [11].

## 7.4 Mixture-of-Experts

Experts specialize in:

* cost modeling
* constraint satisfaction
* feasibility pruning
* local/global heuristics

## 7.5 Policy Search Layer

Beam search, sampling, RL fine-tuning for high-quality outputs.

## 7.6 Amortized Inference

One trained model → thousands of instances solved quickly.

---

# 🛰️ 8. Why Middle Mile?

Middle Mile is the most demanding routing environment:

* multi-hop with facility hierarchy
* asymmetric graph structure
* long-range dependency chains
* complex cutoffs + consolidation constraints
* large network sizes far beyond NCO benchmarks

A perfect testbed for **scalable spatial intelligence**.

---

# 🎯 9. Research Objective

> **Develop a scalable, amortized, constraint-aware neural routing architecture combining graph priors, spatial modeling, and MoE specialization to approximate and accelerate large-scale routing under real-world constraints.**

---

# 🧩 10. Target Contributions

RoutingAGI aims to provide:

* a unified neural routing architecture
* middle-mile dataset generation pipelines
* MILP surrogate baselines and comparisons
* ablations across Transformers vs SSMs vs hybrids
* mechanistic interpretability tools
* ICML-ready experimental framework

---

# 📘 Summary

Existing methods—MILP, heuristics, GNNs, NCO—fail to jointly satisfy scalability, generalization, constraint handling, and amortization.
RoutingAGI proposes a unified approach combining **graph encoders**, **spatial sequence models**, **MoE specialization**, and **neural MILP surrogates**.

---

# 🔎 References

### **Classical Optimization & Routing**

**[1]** Applegate, D., Bixby, R., Chvátal, V., & Cook, W. (2006). *The Traveling Salesman Problem: A Computational Study.* Princeton University Press.
**[2]** Clarke, G., & Wright, J. W. (1964). *Scheduling of Vehicles from a Central Depot to a Number of Delivery Points.* Operations Research.
**[3]** Laporte, G. (2009). *Fifty Years of Vehicle Routing.* Transportation Science.

---

### **Neural Combinatorial Optimization**

**[4]** Vinyals, O., Fortunato, M., & Jaitly, N. (2015). *Pointer Networks.* Advances in Neural Information Processing Systems (NeurIPS).
**[5]** Bello, I., Pham, H., Le, Q. V., Norouzi, M., & Bengio, S. (2016). *Neural Combinatorial Optimization with Reinforcement Learning.* ICLR Workshop.
**[6]** Kool, W., van Hoof, H., & Welling, M. (2018). *Attention, Learn to Solve Routing Problems!* International Conference on Learning Representations (ICLR).
**[7]** Joshi, C. K., Laurent, T., & Bresson, X. (2019). *On Learning Paradigms for the Traveling Salesman Problem.* NeurIPS Workshop on Graph Representation Learning.

---

### **GNN & Graph Transformer Models**

**[8]** Dwivedi, V. P., et al. (2021). *Graph Neural Networks for the Traveling Salesman Problem.*
**[9]** Ying, R., Cai, T., Luo, C., Zheng, S., & Leskovec, J. (2021). *Do Transformers Really Perform Badly for Graph Representation?* (Graphormer) NeurIPS.
**[10]** Wu, Y., Song, L., Zhang, C., & Gao, W. (2021). *Learning to Solve Combinatorial Optimization Problems on Graphs via Deep Reinforcement Learning.* IEEE Transactions on Neural Networks and Learning Systems.

---

### **Learning-Augmented MILP**

**[11]** Nair, V., et al. (2020). *Solving Mixed Integer Programs Using Neural Networks.* arXiv:2012.13349.
**[12]** Cappart, Q., et al. (2021). *Combinatorial Optimization and Reasoning with Graph Neural Networks.* arXiv:2102.09544.

---

### **Mixture-of-Experts & Large-Scale Models**

**[13]** Shazeer, N., et al. (2017). *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* ICLR.
**[14]** Fedus, W., Zoph, B., & Shazeer, N. (2021). *Switch Transformers: Scaling to Trillion Parameter Models With Simple and Efficient Sparsity.* JMLR.
**[15]** DeepSeek AI (2024). *DeepSeek-MoE: Mixture-of-Experts for Scalable Foundation Models.* DeepSeek Technical Report.

---

### **State-Space Models (SSM)**

**[16]** Gu, A., Goel, K., et al. (2022). *S4: Structured State Space for Sequence Modeling.* ICML.
**[17]** Gu, A., Dao, T., et al. (2024). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* arXiv:2401.00589.

---


