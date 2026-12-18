# Neural Sampling with Reweighted Normalizing Flows via the Wasserstein–Fisher–Rao JKO Scheme

Official PyTorch implementation of

> **Neural Sampling with Reweighted Normalizing Flows via the Wasserstein–Fisher–Rao JKO Scheme**<br>
> Chenguang Duan, Johannes Hertrich, Gabriele Steidl<br>
> arXiv:2610.10278, 2026. [[arXiv]](https://arxiv.org/abs/2610.10278) [[PDF]](https://arxiv.org/pdf/2610.10278)

## Overview

The goal is to sample from a target distribution $\pi \propto e^{-E}$ that is known only through its unnormalized energy $E$. We approximate the Wasserstein–Fisher–Rao (WFR) gradient flow of $\mathrm{KL}(\cdot \| \pi)$ with its JKO (minimizing-movement) scheme. 

In the neural implementation, each JKO step learns two time-dependent networks:

- a **velocity field** $v_\theta(t, x)$, which transports the particles (Wasserstein part), and
- a **reaction field** $r_\theta(t, x)$, which changes their weights (Fisher–Rao part).

Together they define a reweighted normalizing flow, integrated as a neural ODE. A particle ensemble starts from a Gaussian base distribution $\mathcal N(0, \sigma^2 I)$ and is pushed through the learned steps one after another. The method tracks the log-density of every particle, the log-mass of the ensemble and an estimate of $\log Z$. After each step the particles are resampled (systematic resampling) and can optionally be corrected with a Metropolis–Hastings step.

## Quick start

Each example script has two modes. Run `train` first, then `sample`:

```bash
# 1) train the velocity / reaction fields of every JKO step and save them
CUDA_VISIBLE_DEVICES=0 python example_shifted_8_modes.py --mode train

# 2) load the trained fields, draw samples and evaluate them
CUDA_VISIBLE_DEVICES=0 python example_shifted_8_modes.py --mode sample
```

- **Train mode** saves one checkpoint per JKO step to `./example_small/<Name>/<Name>_field_<k>.pt`.
- **Sample mode** loads those checkpoints, draws new samples and prints:
  - the log-mass and the $\log Z$ estimate,
  - the sliced energy distance to exact target samples (lower is better).

  It also saves a plot of true samples next to WFR-JKO samples, drawn over the target's density contours, to `./example_small/<Name>/`.

## Examples

| Script | Target | Dim. | `<Name>` |
|---|---|---|---|
| `example_shifted_8_modes.py` | 8 equally weighted Gaussians on the unit circle centered at (−1, 0), covariance 0.01 I | 2 | `Shifted8Modes` |
| `example_shifted_8_peaky.py` | Same as above, but narrower modes (covariance 0.005 I) | 2 | `Shifted8Peaky` |
| `example_mustache.py` | Mustache distribution: a correlated Gaussian (ρ = 0.9) under the volume-preserving map T(x₁, x₂) = (x₁, x₂ − (x₁² − 1)²) | 2 | `Mustache` |
| `example_gmm10.py` | 10 equally weighted Gaussians, means drawn from U[−1, 1]^d, std 0.1 | 10 | `GMM10` |
| `example_gmm20.py` | same | 20 | `GMM20` |
| `example_gmm50.py` | same | 50 | `GMM50` |
| `example_gmm100.py` | same | 100 | `GMM100` |

For the Gaussian mixtures, the plot shows the first two coordinates. `example_gmm100.py` also prints, for each mode, the fraction of samples assigned to it, the RMSE of their mean, and their standard deviation.

In `example_gmm10.py`, `example_mustache.py` and the two `example_shifted_8_*` scripts, `--mode` is required. In `example_gmm20.py`, `example_gmm50.py` and `example_gmm100.py` it defaults to `sample`.


### Main hyper-parameters

| Argument | Meaning |
|---|---|
| `num_jko_steps` | Number of JKO steps. Each step trains one pair of networks. |
| `jko_step_size` | Initial JKO step size τ. |
| `step_size_increase`, `max_step_size`, `max_num_redo` | Adaptive step size. After a successful step, τ is multiplied by `step_size_increase`, up to `max_step_size`. If the effective sample size falls below 80 % of the particles, the step is retrained with a smaller τ, at most `max_num_redo` times. |
| `lam` | Weight λ of the Fisher–Rao part (the reaction kinetic energy is divided by λ). |
| `base_std` | Standard deviation σ of the Gaussian base distribution. |
| `num_steps` | Number of RK4 steps used to integrate the neural ODE over t ∈ [0, 1]. |
| `velocity_arch`, `reaction_arch` | Hidden-layer widths of the dense GELU networks, e.g. `dict(hidden_dims=[128, 128, 128])` (see `WFRJKO/nn.py`). |
| `reaction_bound` | Bounds the reaction field to (−b, b) using b · tanh(r / b). `None` means unbounded. |
| `density_probes` | Number of Hutchinson probes used to estimate the divergence when tracking log-densities. `None` means the exact trace; set a small number for high dimensions. |
| `incremental_sampling` | If `True`, particles for the next step come from pushing the current ensemble through the newly trained field. If `False`, all fields are re-run from the base distribution. Both give the same distribution, but incremental sampling is cheaper. |
| `ema_decay`, `val_size`, `warm_start` | Optional: an exponential moving average of the weights, a held-out validation loss, and initializing step k from step k−1. |

### Metropolis–Hastings correction

The `mh` argument selects the correction applied after each JKO step:

| `mh` | Proposal |
|---|---|
| `None` | No correction. |
| `"data_gaussian"` | Gaussian random walk in data space. |
| `"data_langevin"` | Langevin (MALA) proposal in data space. Needs `target_score_fn`. |
| `"latent_gaussian"` | Gaussian random walk in the latent (base) space. |
| `"latent_langevin"` | Langevin proposal in the latent (base) space. |

The proposal step size is set by `mh_step_size`. With `mh_reuse_density=True`, the data-space corrections reuse the log-density already tracked for each particle instead of recomputing it with the reverse flow, which roughly halves their cost.

## Repository structure

```
WFRJKO/
├── nn.py        # dense time-dependent GELU network f(t, x) for velocity and reaction
├── field.py     # WFRField: neural ODE for the particle, log-weight, kinetic energies and divergence
├── loss.py      # WFR-JKO training objective of one step
├── jko.py       # training of one JKO step; push-forward, reweighting and resampling
├── mh.py        # Metropolis–Hastings corrections (data and latent space, Gaussian and Langevin)
├── sample.py    # sampling through all trained JKO steps
├── train.py     # outer JKO loop with adaptive step size and checkpointing
└── metrics.py   # log Z estimator and sliced energy distance
example_*.py     # experiments (see the table above)
```

## Citation

If you use this code, please cite:

```bibtex
@misc{DHS2026,
title={Neural Sampling with Reweighted Normalizing Flows via the {Wasserstein--Fisher--Rao} {JKO} Scheme},
author={Chenguang Duan and Johannes Hertrich and Gabriele Steidl},
year={2026},
note={arXiv:2610.10278},
url={https://arxiv.org/abs/2610.10278},
}
```
