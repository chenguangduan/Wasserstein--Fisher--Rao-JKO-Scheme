from typing import Tuple, List, Optional, Callable
import math
import torch

from .field import WFRField
from .jko import run_jko_step
from .mh import (MetropolisHastingsDataGaussian, 
                 MetropolisHastingsDataLangevin, 
                 MetropolisHastingsLatentGaussian,
                 MetropolisHastingsLatentLangevin)


@torch.no_grad()
def sample(
        dim: int,
        num_particles: int,
        base_std: float,
        field_list: List[WFRField],
        num_jko_steps: int,
        lam: float,
        num_steps: int,
        mh: Optional[str],
        mh_step_size: Optional[float],
        target_score_fn: Optional[Callable[[torch.Tensor], torch.Tensor]],
        device: torch.device,
        verbose=True,
        batch_size: Optional[int] = None,
        mh_reuse_density: bool = False,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    # Initialize the particles and their log-density 
    particle = base_std * torch.randn(num_particles, dim, device=device)
    const = -0.5 * dim * math.log(2 * math.pi) - dim * math.log(base_std)
    log_density = const - 0.5 * (particle * particle).sum(-1) / base_std ** 2

    # JKO iterations 
    log_mass = torch.zeros((), device=device, dtype=particle.dtype)
    for jko_step in range(num_jko_steps):
        if verbose:
            print(f"--- JKO step {jko_step + 1} / {num_jko_steps} ---")
        # push-forward and resample
        particle, log_density, log_mass = run_jko_step(
            field=field_list[jko_step], 
            init_particle=particle, 
            log_init_density=log_density, 
            init_log_mass=log_mass,
            lam=lam,
            num_steps=num_steps, 
            resample=True,
            batch_size=batch_size)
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
            batch_size=batch_size)
    return particle, log_density, log_mass.detach()


@torch.no_grad()
def apply_mh(
        mh: Optional[str],
        mh_step_size: Optional[float],
        dim: int,
        base_std: float,
        jko_step: int,
        field_list: List[WFRField],
        particle: torch.Tensor,
        log_density: torch.Tensor,
        lam: float,
        num_steps: int,
        target_score_fn: Optional[Callable[[torch.Tensor], torch.Tensor]],
        verbose: bool = True,
        reuse_log_density: bool = False,
        batch_size: Optional[int] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
    """One Metropolis--Hastings rejuvenation step targeting rho_{jko_step+1}.

    reuse_log_density: for the data-space proposals, use the tracked
        log-density of the current particles instead of recomputing it with the
        reverse flow (halves the cost; the proposal density is still computed
        with the reverse flow). batch_size: chunk size for the reverse flow.
    """
    if mh is None:
        return particle, log_density
    kwargs = dict(
        dim=dim,
        base_std=base_std,
        jko_step=jko_step,
        field_list=field_list,
        terminal_particle=particle,
        num_steps=num_steps,
        verbose=verbose)
    data_kwargs = dict(log_density=log_density if reuse_log_density else None, batch_size=batch_size)
    if mh == "data_gaussian":
        if mh_step_size is not None:
            particle, log_density = MetropolisHastingsDataGaussian(
                mh_step_size=mh_step_size, **kwargs, **data_kwargs)
    elif mh == "data_langevin":
        if mh_step_size is not None and target_score_fn is not None:
            particle, log_density = MetropolisHastingsDataLangevin(
                mh_step_size=mh_step_size, target_score_fn=target_score_fn, **kwargs, **data_kwargs)
    elif mh == "latent_gaussian":
        if mh_step_size is not None:
            particle, log_density = MetropolisHastingsLatentGaussian(mh_step_size=mh_step_size, lam=lam, **kwargs)
    elif mh == "latent_langevin":
        if mh_step_size is not None:
            particle, log_density = MetropolisHastingsLatentLangevin(mh_step_size=mh_step_size, lam=lam, **kwargs)
    else:
        raise ValueError(f"Invalid mh: {mh}.")
    return particle, log_density
