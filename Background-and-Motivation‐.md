# 📘 Problem Setting

Large-scale routing problems—such as the Traveling Salesman Problem (TSP), Capacitated Vehicle Routing Problem (CVRP), Pickup-and-Delivery Problems (PDP), and multi-stage network flow models—form the computational backbone of logistics and transportation planning.<sup>[1](#ref1)</sup><sup>[2](#ref2)</sup><sup>[3](#ref3)</sup>

These problems are typically modeled using **Mixed Integer Linear Programs (MILP)**, which offer optimality guarantees. However, real-world Middle Mile routing (FC ↔ SC ↔ DS) diverges significantly from classical formulations due to:

- heterogeneous node & facility types  
- capacity, consolidation & cutoff constraints  
- time-dependent travel costs  
- evolving graph structure  
- stochastic demand & travel times  
- rolling-horizon replanning  

These complexities produce **high-dimensional spatiotemporal decision landscapes** for which classical optimization becomes computationally infeasible at scale.

---

# ⚠️ Limitations of Existing Methods

The routing literature spans four major methodological families—MILP, heuristics, neural combinatorial optimization, and graph neural networks. Each captures part of the problem, but none satisfies real-world scale + constraint complexity + generalization + amortization jointly.

## 1. Classical Optimization (MILP)

MILP solvers provide exact or near-exact solutions but suffer from fundamental barriers:<sup>[1](#ref1)</sup><sup>[3](#ref3)</sup>

- exponential scaling under additional constraints  
- extreme sensitivity to formulation  
- difficulty incorporating stochastic signals  
- no amortization across instances  
- infeasible runtimes on networks with >200 nodes  

Thus, pure MILP is unsuitable for real-time or at-scale Middle Mile planning.

---

## 2. Heuristics & Metaheuristics

LKH, tabu search, simulated annealing, genetic algorithms, and local search remain widely used in industry.<sup>[2](#ref2)</sup>

Limitations include:

- weak generalization to new networks  
- extensive manual tuning  
- brittleness under complex constraint compositions  
- no cross-instance learning  
- inability to adapt to dynamic conditions  

These algorithms act as **static, handcrafted routing policies**, not adaptive solvers.

---

## 3. Neural Combinatorial Optimization (NCO)

Models such as Pointer Networks, attention-based decoders, Transformer routing heads, and RL-based solvers show strong promise.<sup>[4](#ref4)</sup><sup>[5](#ref5)</sup><sup>[6](#ref6)</sup><sup>[7](#ref7)</sup>

However:

- trained almost exclusively on small synthetic data (TSP20–100)  
- struggle to scale to large route lengths  
- fail to incorporate heterogeneous constraints  
- generalize poorly to real networks  
- often rely on MILP-generated labels  
- limited interpretability  

NCO provides a stepping stone, but not a deployment-ready solution.

---

## 4. Graph Neural Networks (GNNs) & Graph Transformers

GNNs, MPNNs, and Graphormer variants excel at structural encoding.<sup>[8](#ref8)</sup><sup>[9](#ref9)</sup><sup>[10](#ref10)</sup>

Key weaknesses:

- difficulty capturing long-range dependencies  
- oversmoothing limits deep architectures  
- poor integration of temporal dynamics  
- scalability issues beyond ~1k nodes  
- insufficient sequential reasoning capability  

GNNs are **encoders**, but not **planners**.

---

## 🔍 Summary of Limitations

| Requirement | MILP | Heuristics | NCO | GNNs |
|------------|------|-----------|-----|------|
| Large-scale (100–1000 nodes) | ❌ | ⚠️ | ❌ | ⚠️ |
| Real-world constraints (cutoffs, capacities) | ⚠️ | ❌ | ❌ | ⚠️ |
| Generalization | ❌ | ❌ | ❌ | ❌ |
| Amortized inference | ❌ | ❌ | ✔️ | ✔️ |
| Interpretability | ⚠️ | ⚠️ | ❌ | ⚠️ |
| Long-range reasoning | ⚠️ | ❌ | ⚠️ | ❌ |

No existing method meets all real-world objectives simultaneously—revealing a clear methodological gap.

---

# 🚀 Opportunity: Spatial Reasoning + Constraint Modeling + Amortization

Recent breakthroughs in large-scale sequence modeling—Transformers, State Space Models (SSMs), and Mixture-of-Experts architectures—offer a new opportunity:<sup>[13](#ref13)</sup><sup>[14](#ref14)</sup><sup>[15](#ref15)</sup><sup>[16](#ref16)</sup><sup>[17](#ref17)</sup>

### 🌐 What’s missing today?

There is **no unified architecture** that:

- encodes graph structure + temporal dynamics  
- models long-range spatial dependencies  
- learns feasibility and cost landscapes  
- supports domain-specialized constraint handling  
- provides amortized, instance-level inference  
- scales to real-world Middle Mile graphs  

This gap motivates **RoutingAGI**.

---

# 🧠 Proposed Approach: RoutingAGI

RoutingAGI introduces a unified neural architecture for scalable routing, integrating:

## **1. Graph + Temporal Encoders**  
Encode facility hierarchy, topology, travel distances, time windows, and dynamic signals.

## **2. Spatial Transformers & State Space Models (SSMs)**  
Model long-range spatiotemporal dependencies across the routing graph.<sup>[16](#ref16)</sup><sup>[17](#ref17)</sup>  
Enable global reasoning beyond local message passing.

## **3. Neural MILP Surrogate**  
Learn feasibility, constraint satisfaction, and cost structures directly from routing data.<sup>[11](#ref11)</sup>  
Approximate complex MILP landscapes without explicit solver calls.

## **4. Mixture-of-Experts (MoE)**  
Specialize computations for:

- constraint evaluation  
- cost modeling  
- feasibility pruning  
- local vs. global heuristic search  

Inspired by large sparse models.<sup>[13](#ref13)</sup><sup>[14](#ref14)</sup><sup>[15](#ref15)</sup>

## **5. Policy Search Layer**  
Integrate neural predictions with:

- beam search  
- sampling strategies  
- RL-based refinement  

Ensures high-quality solutions even under complex constraints.

## **6. Amortized Inference Engine**  
Once trained → solve thousands of routing instances instantly.

Ideal for:

- real-time replanning  
- large-scale simulation  
- what-if analysis  
- dynamic load balancing  

---

# 📘 Summary

Classical optimization, heuristics, NCO, and GNNs each solve parts of the routing puzzle—but none deliver a solution that is scalable, constraint-aware, adaptive, generalizable, and amortized.

**RoutingAGI** introduces a new paradigm by pairing graph priors with spatial reasoning, neural MILP surrogates, and MoE specialization to build the next generation of industrial-scale routing solvers.

---

# 🔎 References (All Verified Links)

### Classical Optimization & Routing  
<a id="ref1"></a>**[1]** Applegate et al. (2006). *The Traveling Salesman Problem: A Computational Study.*  
📎 https://press.princeton.edu/books/hardcover/9780691129938/the-traveling-salesman-problem  

<a id="ref2"></a>**[2]** Clarke & Wright (1964). *Scheduling of Vehicles from a Central Depot to a Number of Delivery Points.*  
📎 https://www.jstor.org/stable/167703  

<a id="ref3"></a>**[3]** Laporte (2009). *Fifty Years of Vehicle Routing.*  
📎 https://pubsonline.informs.org/doi/10.1287/trsc.1080.0301  

---

### Neural Combinatorial Optimization  
<a id="ref4"></a>**[4]** Vinyals et al. (2015). *Pointer Networks.*  
📎 https://arxiv.org/abs/1506.03134  

<a id="ref5"></a>**[5]** Bello et al. (2016). *Neural Combinatorial Optimization with RL.*  
📎 https://arxiv.org/abs/1611.09940  

<a id="ref6"></a>**[6]** Kool et al. (2018). *Attention, Learn to Solve Routing Problems!*  
📎 https://arxiv.org/abs/1803.08475  

<a id="ref7"></a>**[7]** Joshi et al. (2019). *On Learning Paradigms for the Traveling Salesman Problem.*  
📎 https://arxiv.org/abs/1910.07210  

---

### GNN & Graph Transformers  
<a id="ref8"></a>**[8]** Dwivedi et al. (2021). *Graph Neural Networks for the TSP.*  
📎 https://graphdeeplearning.github.io/files/informs-oct2019.pdf  

<a id="ref9"></a>**[9]** Ying et al. (2021). *Graphormer.*  
📎 https://arxiv.org/abs/2106.05234  

<a id="ref10"></a>**[10]** Wu et al. (2021). *Learning to Solve Combinatorial Optimization Problems on Graphs via Deep RL.*  
📎 https://arxiv.org/abs/1911.00411  

---

### Learning-Augmented MILP  
<a id="ref11"></a>**[11]** Nair et al. (2020). *Solving Mixed Integer Programs Using Neural Networks.*  
📎 https://arxiv.org/abs/2012.13349  

<a id="ref12"></a>**[12]** Cappart et al. (2021). *Combinatorial Optimization and Reasoning with Graph Neural Networks.*  
📎 https://arxiv.org/abs/2102.09544  

---

### Mixture-of-Experts & Large Models  
<a id="ref13"></a>**[13]** Shazeer et al. (2017). *Sparsely-Gated Mixture-of-Experts Layer.*  
📎 https://arxiv.org/abs/1701.06538  

<a id="ref14"></a>**[14]** Fedus et al. (2021). *Switch Transformers.*  
📎 https://arxiv.org/abs/2101.03961  

<a id="ref15"></a>**[15]** DeepSeek AI (2024). *DeepSeek-MoE.*  
📎 https://arxiv.org/abs/2401.06066  

---

### State Space Models (SSM)  
<a id="ref16"></a>**[16]** Gu et al. (2022). *S4: Structured State Space Models.*  
📎 https://arxiv.org/abs/2111.00396  

<a id="ref17"></a>**[17]** Gu et al. (2024). *Mamba.*  
📎 https://arxiv.org/abs/2312.00752  
