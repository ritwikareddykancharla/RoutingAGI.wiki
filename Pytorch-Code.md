
* Route VAE: `q(z|route)` + `p(route|z)`
* Latent diffusion prior on `z`
* Loss functions wired up
---

## 🧱 1. Imports + Helpers

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"
```

---

## 🚛 2. Route Encoder (VAE) — `q(z|route)`

* Input: tokenized route `routes` of shape `[B, T]` (node IDs)
* Output: `mu, logvar` → sample `z`

```python
class RouteEncoder(nn.Module):
    def __init__(self, num_nodes, d_model=256, latent_dim=128, max_len=512):
        super().__init__()
        self.d_model = d_model
        self.token_embed = nn.Embedding(num_nodes, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=8,
            dim_feedforward=4 * d_model,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)

        self.mu = nn.Linear(d_model, latent_dim)
        self.logvar = nn.Linear(d_model, latent_dim)

    def forward(self, routes):
        """
        routes: LongTensor [B, T]
        """
        B, T = routes.shape
        pos = torch.arange(T, device=routes.device).unsqueeze(0).expand(B, T)
        x = self.token_embed(routes) + self.pos_embed(pos)  # [B, T, d]

        h = self.encoder(x)  # [B, T, d]
        # use first token as "CLS" summary
        h_cls = h[:, 0, :]  # [B, d]

        mu = self.mu(h_cls)           # [B, latent_dim]
        logvar = self.logvar(h_cls)   # [B, latent_dim]
        return mu, logvar

    def sample_z(self, routes):
        mu, logvar = self(routes)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z, mu, logvar
```

---

## 🔁 3. Route Decoder — `p(route|z)`

* Autoregressive decoder conditioned on latent `z`
* Here: simple “decode full sequence in one shot with teacher forcing”

```python
class RouteDecoder(nn.Module):
    def __init__(self, num_nodes, d_model=256, latent_dim=128, max_len=512):
        super().__init__()
        self.d_model = d_model
        self.token_embed = nn.Embedding(num_nodes, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)

        self.z_proj = nn.Linear(latent_dim, d_model)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=8,
            dim_feedforward=4 * d_model,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=4)

        self.output = nn.Linear(d_model, num_nodes)

    def forward(self, z, targets):
        """
        z: [B, latent_dim]
        targets: [B, T] (teacher-forced route tokens)
        """
        B, T = targets.shape
        pos = torch.arange(T, device=targets.device).unsqueeze(0).expand(B, T)
        tgt_emb = self.token_embed(targets) + self.pos_embed(pos)  # [B, T, d]

        # latent conditioning: repeat z across time as "memory"
        memory = self.z_proj(z).unsqueeze(1)  # [B, 1, d]

        # causal mask for decoder (no looking ahead)
        tgt_mask = torch.triu(
            torch.ones(T, T, device=targets.device) * float("-inf"),
            diagonal=1
        )

        h = self.decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask
        )  # [B, T, d]

        logits = self.output(h)  # [B, T, num_nodes]
        return logits
```

---

## 🌫️ 4. Latent Diffusion Prior — `p(z)` in latent space

Minimal 1D denoiser (MLP over latent vector):

```python
class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.lin1 = nn.Linear(dim, dim)
        self.lin2 = nn.Linear(dim, dim)

    def forward(self, t):
        """
        t: LongTensor [B] with timesteps
        """
        half_dim = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half_dim, device=t.device) / (half_dim - 1)
        )  # [half_dim]
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)  # [B, half_dim]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # [B, dim]
        emb = F.silu(self.lin1(emb))
        emb = self.lin2(emb)
        return emb


class LatentDiffusionPrior(nn.Module):
    def __init__(self, latent_dim=128, time_dim=128):
        super().__init__()
        self.time_embed = TimeEmbedding(time_dim)

        self.mlp = nn.Sequential(
            nn.Linear(latent_dim + time_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, latent_dim)
        )

    def forward(self, z_t, t):
        """
        z_t: [B, latent_dim]
        t: LongTensor [B] timestep indices
        """
        t_emb = self.time_embed(t)  # [B, time_dim]
        x = torch.cat([z_t, t_emb], dim=-1)  # [B, latent_dim + time_dim]
        eps_pred = self.mlp(x)  # [B, latent_dim]
        return eps_pred
```

---

## 📈 5. Diffusion Utilities (noise schedule + loss)

```python
class DiffusionSchedule:
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.timesteps = timesteps
        self.device = device
        betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod

    def q_sample(self, z0, t, noise=None):
        """
        z0: [B, latent_dim]
        t: [B] LongTensor of timesteps
        """
        if noise is None:
            noise = torch.randn_like(z0)
        alpha_bar_t = self.alphas_cumprod[t].unsqueeze(-1)  # [B, 1]
        return torch.sqrt(alpha_bar_t) * z0 + torch.sqrt(1 - alpha_bar_t) * noise, noise
```

Diffusion loss:

```python
def diffusion_loss(prior_model, schedule, z0):
    """
    prior_model: LatentDiffusionPrior
    schedule: DiffusionSchedule
    z0: [B, latent_dim] (sampled from encoder posterior)
    """
    B = z0.size(0)
    t = torch.randint(0, schedule.timesteps, (B,), device=z0.device).long()
    z_t, noise = schedule.q_sample(z0, t)
    eps_pred = prior_model(z_t, t)
    return F.mse_loss(eps_pred, noise)
```

---

## 🧮 6. Loss Functions (VAE + Diffusion + Decoder)

### KL term:

```python
def kl_gaussian(mu, logvar):
    # KL(N(mu, sigma) || N(0, I))
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()
```

### VAE recon + KL:

```python
def vae_recon_loss(decoder, z, routes, ignore_index=-100):
    """
    Teacher-forced CE over sequence.
    routes: [B, T]
    We predict tokens 1..T given 0..T-1 (shifted).
    """
    B, T = routes.shape
    # input = routes[:, :-1], target = routes[:, 1:]
    inp = routes[:, :-1]
    tgt = routes[:, 1:]

    logits = decoder(z, inp)  # [B, T-1, num_nodes]
    logits = logits.reshape(-1, logits.size(-1))
    tgt = tgt.reshape(-1)

    loss = F.cross_entropy(logits, tgt, ignore_index=ignore_index)
    return loss
```

Full combo:

```python
def compute_losses(
    encoder, decoder, prior_model, schedule,
    routes,
    beta_kl=0.1,
    w_diff=1.0,
    w_dec=1.0
):
    """
    routes: [B, T] long tensor of node ids
    """
    # 1. VAE posterior + latent samples
    z, mu, logvar = encoder.sample_z(routes)

    # 2. Reconstruction loss
    L_recon = vae_recon_loss(decoder, z, routes)

    # 3. KL loss between posterior and standard normal
    L_kl = kl_gaussian(mu, logvar)

    # 4. Diffusion prior loss in latent space
    # Here we treat z as z0 samples.
    L_diff = diffusion_loss(prior_model, schedule, z.detach())  # detach to stabilise

    # master loss (decoder currently only used in VAE)
    L_vae = L_recon + beta_kl * L_kl
    L_total = L_vae + w_diff * L_diff

    loss_dict = {
        "L_total": L_total,
        "L_recon": L_recon,
        "L_kl": L_kl,
        "L_diff": L_diff
    }
    return loss_dict
```

---

## 🏃‍♀️ 7. Tiny Training Loop Skeleton

You can wire this up like:

```python
# hyperparams
num_nodes = 500       # set to your graph’s node id space
d_model = 256
latent_dim = 128
max_len = 128
timesteps = 1000

encoder = RouteEncoder(num_nodes, d_model, latent_dim, max_len).to(device)
decoder = RouteDecoder(num_nodes, d_model, latent_dim, max_len).to(device)
prior_model = LatentDiffusionPrior(latent_dim=latent_dim).to(device)
schedule = DiffusionSchedule(timesteps=timesteps, device=device)

params = list(encoder.parameters()) + \
         list(decoder.parameters()) + \
         list(prior_model.parameters())

optimizer = torch.optim.AdamW(params, lr=1e-4)

for step in range(10000):
    # get a batch of real routes: routes [B, T] LongTensor
    # TODO: replace this with real data loader
    B = 8
    T = 32
    routes = torch.randint(0, num_nodes, (B, T), device=device)

    optimizer.zero_grad()
    loss_dict = compute_losses(
        encoder, decoder, prior_model, schedule,
        routes,
        beta_kl=0.1,
        w_diff=1.0,
        w_dec=1.0
    )
    loss_dict["L_total"].backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    optimizer.step()

    if step % 100 == 0:
        print(
            step,
            {k: float(v.detach().cpu().item()) for k, v in loss_dict.items()}
        )
```

---

## 🌈 Where you plug RoutingAGI magic later

* **Constraint MoE** → inside `RouteDecoder` (mask logits for invalid nodes)
* **Graph context** → pass node embeddings as `memory` instead of just `z_proj(z)`
* **Critic / cost model** → separate module taking routes or z and adding extra losses
* **Mamba** → swap Transformer blocks with your Mamba-based decoder/encoder

---
