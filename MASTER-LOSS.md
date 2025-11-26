# MASTER LOSS = L_VAE + L_Diffusion + L_Decoder + L_Constraint + L_Critic

You’re training 5 things at once:

1. Route Encoder (VAE-style posterior)
2. Latent Diffusion Prior
3. Route Decoder
4. Constraint-MoE
5. Critic (cost/feasibility estimator)

Let’s break each one.

---

# 1️⃣ **VAE Loss (Route → z)**

This teaches the latent space to capture route structure.

### 🔹 **Reconstruction Loss (sequence-level cross-entropy)**

```
L_recon = CE( decoded_route , original_route )
```

This forces the encoder + decoder to actually encode the route meaningfully.

### 🔹 **KL Divergence (posterior vs N(0, I))**

```
L_kl = KL( N(mu, σ), N(0, I) )
```

This ensures z lives in a smooth, Gaussian-ish space that diffusion can model.

### 📦 **Combined VAE term**

```
L_VAE = L_recon + β * L_kl
```

* Set β = 0.1–1.0
* Use KL annealing for stability.

---

# 2️⃣ **Diffusion Loss (latent prior)**

Latent Diffusion learns the **distribution of good routes**.

You train it with *noise prediction*:

```
L_diffusion = || ε_pred - ε_true ||²
```

Where:

* `ε_pred = denoiser(z_t, t)`
* `ε_true` is the Gaussian noise added during forward diffusion
* Use cosine noise schedule for stability

This aligns the diffusion prior with the VAE latent distribution.

---

# 3️⃣ **Decoder Loss (latent → route)**

When training with diffusion-sampled latents, you decode a route.

This is again **cross-entropy over next-node prediction**:

```
L_decoder = CE( decoder(z_prior), target_route_tokens )
```

For generation diversity, use:

* Teacher forcing sometimes
* Free-form sampling sometimes
* Scheduled sampling optional

---

# 4️⃣ **Constraint-MoE Loss (domain-aware gating)**

This is where RoutingAGI gets Amazon-coded 😭💅

Each expert handles a specific constraint type:

* Capacity
* Time windows
* Node transitions (DS→FC forbidden)
* Leg duration / cutoff
* Geographic validity
* etc.

### Loss has 3 parts:

### 🔸 **(A) Hard mask / penalty**

```
L_invalid = Σ invalid_actions * λ_mask
```

Invalid actions = node transitions not allowed by Amazon network topology.

### 🔸 **(B) Soft constraint loss (for continuous constraints)**

Examples:

* load > capacity
* ETA > cutoff time
* route too long

```
L_soft = Σ max(0, constraint_violation) * λ_soft
```

### 🔸 **(C) MoE Gating Entropy Loss**

Ensures experts specialize:

```
L_gate = H(gating_distribution) * λ_gate
```

tl;dr:

* low entropy → experts collapse → BAD
* controlled entropy → specialization → GOOD

📦 **Combined constraint loss**

```
L_constraint = L_invalid + L_soft + L_gate
```

---

# 5️⃣ **Critic Loss (value & feasibility predictor)**

Critic predicts:

* Cost
* SLA satisfaction
* Feasibility probability
* Constraint violation severity

### 🔹 **Value Regression**

```
L_value = || critic(route) - true_cost ||²
```

### 🔹 **Feasibility Binary CE**

```
L_feas = BCE( critic_feasible(route), feasible_flag )
```

### 🔹 **Contrastive Latent-Route Energy**

Encourage latent z from good routes to have lower energy:

```
L_energy = E(z_good) - E(z_bad)
```

This helps the latent space align with critic scores.

📦 Combined critic loss:

```
L_critic = L_value + L_feas + α * L_energy
```

---

# 🧬 **Everything Together (MASTER FORMULA)**

```
L_total =

    L_VAE
  + w_diff * L_diffusion
  + w_dec * L_decoder
  + w_con * L_constraint
  + w_crit * L_critic
```

### Recommended weights:

```
w_diff = 1
w_dec = 1
w_con = 4     (constraints matter A LOT for routing)
w_crit = 2
```

---

# Training Schedule

To avoid chaos:

### **Phase 1 — VAE Warmup**

Train encoder+decoder only
(learn structured z-space)

### **Phase 2 — Diffusion Prior**

Freeze encoder; train diffusion on z’s

### **Phase 3 — Joint Training**

Unfreeze all
Train decoder + constraint MoE + critic + diffusion

### **Phase 4 — RL Fine-Tuning (optional)**

Use critic as value function
Train Mamba policy to improve cost/feasibility

---
