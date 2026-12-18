import os
from typing import Callable, List, Optional, cast
import math 

import torch

from .field import WFRField
from .jko import train_jko_step, run_jko_step
from .metrics import log_Z_estimator
from .sample import sample, apply_mh


def train(
    energy_fn: Callable[[torch.Tensor], torch.Tensor],
    dim: int,
    num_particles: int,
    base_std: float,
    num_jko_steps: int,
    jko_step_size: float,
    step_size_increase: float,
    max_num_redo: int,
    max_step_size: float,
    lam: float,
    velocity_arch: dict,
    num_steps: int,
    num_epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    verbose: bool,
    seed: int,
    folder: str,
    distribution_name: str,
    ema_decay: Optional[float],
    reaction_bound: Optional[float],
    mh: Optional[str],
    mh_step_size: Optional[float],
    target_score_fn: Optional[Callable[[torch.Tensor], torch.Tensor]],
    batch_size_inference: Optional[int] = None,
    reaction_arch: Optional[dict] = None,
    incremental_sampling: bool = False,
    callback: Optional[Callable[..., None]] = None,
    warm_start: bool = False,
    density_probes: Optional[int] = None,
    mh_reuse_density: bool = False,
    val_size: int = 0,
) -> List[WFRField]:
    """Train the WFR-JKO fields step by step.

    callback: optional function called after every JKO step with keyword
        arguments jko_step, particle, log_density, log_mass, jko_step_size
        (e.g. for logging a metric along the iterations).

    velocity_arch / reaction_arch: network configs, see WFRJKO.nn.build_net.
        If reaction_arch is None, the reaction network uses velocity_arch.
    incremental_sampling: if True, the particles for the next JKO step are
        obtained by pushing the *current* particle ensemble through the newly
        trained field (+ resampling + MH). This has the same distribution as
        re-running sample() from the base distribution through all fields
        (the default, original behaviour), but costs O(K^2) instead of O(K^3)
        field evaluations over K JKO steps.
    warm_start: if True, the fields of JKO step k are initialized with the
        trained fields of step k-1 instead of zero output layers.
    density_probes: if set, the divergence in the density bookkeeping
        (sampling and MH) is a Hutchinson estimate with this many probes
        instead of the exact trace (much cheaper in high dimension).
    mh_reuse_density: the data-space MH step reuses the tracked log-density
        of the current particles instead of recomputing it (half the cost).
    val_size: number of held-out particles whose loss is printed per epoch.
    """
    torch.manual_seed(seed)
    os.makedirs(folder, exist_ok=True)
    
    # Initialize the particles and their log-density 
    particle = base_std * torch.randn(num_particles, dim, device=device)
    const = -0.5 * dim * math.log(2 * math.pi) - dim * math.log(base_std)
    log_density = const - 0.5 * (particle * particle).sum(-1) / base_std ** 2

    log_mass = torch.tensor(0.0, device=device, dtype=particle.dtype)
    log_Z = log_Z_estimator(particle, -log_density, energy_fn, log_mass=log_mass)
    print(f"Initial log Z: {log_Z}")

    # JKO iterations 
    field_current = None
    field_list = []
    for jko_step in range(num_jko_steps):
        trial_jko_step_size = jko_step_size
        if verbose:
            print(f"--- JKO step {jko_step + 1} / {num_jko_steps} ---")
        # Train the fields in the current JKO step 
        for _ in range(max_num_redo):
            field = WFRField(
                input_dim=dim,
                reaction_bound=reaction_bound,
                velocity_arch=velocity_arch,
                reaction_arch=reaction_arch,
                density_probes=density_probes).to(device)
            if warm_start and field_list:
                field.load_state_dict(field_list[-1].state_dict())
            field_current = train_jko_step(
                field=field, 
                init_particle=particle, 
                init_log_density=log_density, 
                log_mass=log_mass,
                energy_fn=energy_fn, 
                jko_step_size=trial_jko_step_size, 
                lam=lam, 
                num_steps=num_steps,
                num_epochs=num_epochs, 
                batch_size=batch_size, 
                learning_rate=learning_rate, 
                verbose=verbose,
                ema_decay=ema_decay,
                val_size=val_size)
            with torch.no_grad():
                _, terminal_psi, _, _, _ = field.simulate(
                    init_particle=particle, 
                    log_mass=log_mass, 
                    lam=lam, 
                    num_steps=num_steps,
                    exact_div=True, 
                    create_graph=False,
                    compute_action=False,
                    compute_divergence=False,
                    compute_reaction=True)
            terminal_weight = torch.softmax(terminal_psi, 0)
            terminal_weight_normalized = terminal_weight.clone() / terminal_weight.sum()
            ess = 1.0 / (terminal_weight_normalized * terminal_weight_normalized).sum()
            print(f"Effective sample size: {ess.item()}")

            if torch.isfinite(ess) and ess >= 0.8 * len(particle):
                break 
            else:
                print(f"Too small effective sample size. Redo training with smaller jko step size")

            trial_jko_step_size = trial_jko_step_size / step_size_increase
        else:
            raise Warning(f"JKO step {jko_step + 1} failed the ESS threshold "
                          f"after {max_num_redo} attempts.")

        jko_step_size = min(trial_jko_step_size * step_size_increase, max_step_size)
        print(f"New JKO step size {jko_step_size}")
        # Store the learned fields
        field_current = cast(WFRField, field_current)
        field_current.eval()
        field_list.append(field_current)
        # Store the learned fields
        path = os.path.join(folder, f"{distribution_name}_field_{jko_step+1}.pt")
        
        torch.save(field_current.state_dict(), path)
        print(f"saved {jko_step+1}-th field to {distribution_name}_field_{jko_step+1}.pt")

        print(f"Sampling in {jko_step+1}-th JKO training step.")
        if incremental_sampling:
            particle, log_density, log_mass = run_jko_step(
                field=field_current,
                init_particle=particle,
                log_init_density=log_density,
                init_log_mass=log_mass,
                lam=lam,
                num_steps=num_steps,
                resample=True,
                batch_size=batch_size_inference)
            particle, log_density = apply_mh(
                mh=mh,
                mh_step_size=mh_step_size,
                dim=dim,
                base_std=base_std,
                jko_step=jko_step,
                field_list=field_list,
                particle=particle,
                log_density=log_density,
                lam=lam,
                num_steps=num_steps,
                target_score_fn=target_score_fn,
                verbose=verbose,
                reuse_log_density=mh_reuse_density,
                batch_size=batch_size_inference)
        else:
            particle, log_density, log_mass = sample(
                dim=dim, 
                num_particles=num_particles,
                base_std=base_std,
                field_list=field_list,
                num_jko_steps=len(field_list),
                lam=lam,
                num_steps=num_steps,
                mh=mh,
                mh_step_size=mh_step_size,
                target_score_fn=target_score_fn,
                device=device,
                verbose=verbose,
                batch_size=batch_size_inference,
                mh_reuse_density=mh_reuse_density)
        log_Z = log_Z_estimator(particle, -log_density, energy_fn, log_mass)
        print(f"log Z: {log_Z}, log mass: {log_mass}, mass: {log_mass.exp()}")
        if callback is not None:
            callback(jko_step=jko_step, particle=particle, log_density=log_density,
                     log_mass=log_mass, jko_step_size=trial_jko_step_size)
    return field_list


