from typing import Tuple, List, Callable, Optional
import math 

import torch

from .field import WFRField


def _chunks(
    particle: torch.Tensor, 
    batch_size: Optional[int],
) -> Tuple[torch.Tensor, ...]:
    if batch_size is None:
        return (particle,)
    return particle.split(batch_size)


@torch.no_grad()
def MetropolisHastingsDataGaussian(
        dim: int,
        base_std: float,  
        jko_step: int,      
        field_list: List[WFRField],
        terminal_particle: torch.Tensor,
        num_steps: int,
        mh_step_size: float,
        verbose: bool = False,
        log_density: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
    """log_density: if given, the (already tracked) log-density of the current
    particles is reused instead of being recomputed by the reverse flow, which
    halves the cost of the MH step. batch_size: chunk size for the reverse flow."""
    device = terminal_particle.device
    num_particles = terminal_particle.size(0)

    terminal_particle_clone = terminal_particle.clone()
    if log_density is not None:
        terminal_log_density_clone = log_density.clone()
    else:
        terminal_log_density_clone = _flow_log_density(
            terminal_particle=terminal_particle_clone,
            dim=dim,
            base_std=base_std,
            jko_step=jko_step,
            field_list=field_list,
            num_steps=num_steps,
            batch_size=batch_size)

    perturbation = mh_step_size * torch.randn_like(terminal_particle_clone)
    terminal_particle_proposal = terminal_particle_clone + perturbation
    # Density of the proposal via the same invert->forward path.
    terminal_log_density_proposal = _flow_log_density(
        terminal_particle=terminal_particle_proposal,
        dim=dim,
        base_std=base_std,
        jko_step=jko_step,
        field_list=field_list,
        num_steps=num_steps,
        batch_size=batch_size)

    # Metropolis--Hastings
    log_alpha = terminal_log_density_proposal - terminal_log_density_clone
    accept = torch.log(torch.rand(num_particles, device=device)) < log_alpha
    accept_col = accept.unsqueeze(-1)
    terminal_particle_clone = torch.where(accept_col, terminal_particle_proposal, terminal_particle_clone)
    terminal_log_density_clone = torch.where(accept, terminal_log_density_proposal, terminal_log_density_clone)

    rate = accept.float().mean().item()
    if verbose:
        print(f"accept {rate:5.1%}  step_size {mh_step_size:.3f}")

    return terminal_particle_clone, terminal_log_density_clone


@torch.no_grad()
def MetropolisHastingsDataLangevin(
        dim: int,
        base_std: float,  
        jko_step: int,      
        field_list: List[WFRField],
        terminal_particle: torch.Tensor,
        num_steps: int,
        mh_step_size: float,
        target_score_fn: Callable[[torch.Tensor], torch.Tensor],
        verbose: bool = False,
        log_density: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
    device = terminal_particle.device
    num_particles = terminal_particle.size(0)

    terminal_particle_clone = terminal_particle.clone()
    if log_density is not None:
        terminal_log_density_clone = log_density.clone()
    else:
        terminal_log_density_clone = _flow_log_density(
            terminal_particle=terminal_particle_clone,
            dim=dim,
            base_std=base_std,
            jko_step=jko_step,
            field_list=field_list,
            num_steps=num_steps,
            batch_size=batch_size)

    def evaluate_score(x):
        with torch.enable_grad():
            score_input = x.detach().requires_grad_(True)
            score = target_score_fn(score_input)
        return score.detach()

    # Propose samples using Langevin Monte Carlo
    noise = math.sqrt(2.0 * mh_step_size) * torch.randn_like(terminal_particle_clone)
    score = evaluate_score(terminal_particle_clone)
    terminal_particle_proposal = terminal_particle_clone + mh_step_size * score + noise
    # Density of the proposal via the same invert->forward path.
    terminal_log_density_proposal = _flow_log_density(
        terminal_particle=terminal_particle_proposal,
        dim=dim,
        base_std=base_std,
        jko_step=jko_step,
        field_list=field_list,
        num_steps=num_steps,
        batch_size=batch_size)
    
    def _log_gaussian_density(
            particle: torch.Tensor,
            mean: torch.Tensor,
            variance: float
            ) -> torch.Tensor:
        diff = particle - mean
        return - 0.5 * (diff * diff).sum(-1) / variance
    
    score_proposal = evaluate_score(terminal_particle_proposal)
    proposal_density_proposal2current = _log_gaussian_density(
        particle=terminal_particle_clone,
        mean=terminal_particle_proposal + mh_step_size * score_proposal,
        variance=2.0 * mh_step_size)
    proposal_density_current2proposal = _log_gaussian_density(
        particle=terminal_particle_proposal,
        mean=terminal_particle_clone + mh_step_size * score,
        variance=2.0 * mh_step_size)

    # Metropolis--Hastings
    log_alpha = terminal_log_density_proposal + proposal_density_proposal2current
    log_alpha = log_alpha - terminal_log_density_clone - proposal_density_current2proposal
    accept = torch.log(torch.rand(num_particles, device=device)) < log_alpha
    accept_col = accept.unsqueeze(-1)
    terminal_particle_clone = torch.where(accept_col, terminal_particle_proposal, terminal_particle_clone)
    terminal_log_density_clone = torch.where(accept, terminal_log_density_proposal, terminal_log_density_clone)

    rate = accept.float().mean().item()
    if verbose:
        print(f"accept {rate:5.1%}  step_size {mh_step_size:.3f}")

    return terminal_particle_clone, terminal_log_density_clone


@torch.no_grad()
def MetropolisHastingsLatentGaussian(
        dim: int,
        base_std: float,  
        jko_step: int,      
        field_list: List[WFRField],
        terminal_particle: torch.Tensor,
        lam: float,
        num_steps: int,
        mh_step_size: float,
        verbose: bool = False,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
    device = terminal_particle.device
    num_particles = terminal_particle.size(0)

    terminal_particle_clone = terminal_particle.clone()

    # from terminal to base 
    base_particle = _terminal_to_base(
        terminal_particle=terminal_particle_clone,
        jko_step=jko_step,
        field_list=field_list,
        num_steps=num_steps)
    # proposal in base space: Gaussian
    perturbation = mh_step_size * torch.randn_like(base_particle)
    base_particle_proposal = base_particle + perturbation
    base_log_density = _log_density_gaussian_fn(dim=dim, particle=base_particle, std=base_std)
    base_log_density_proposal = _log_density_gaussian_fn(dim=dim, particle=base_particle_proposal, std=base_std)
    # from base to terminal
    _, terminal_log_density_clone, log_weight_sum_clone = _base_to_terminal(
        base_particle=base_particle,
        base_log_density=base_log_density,
        jko_step=jko_step,
        field_list=field_list,
        lam=lam,
        num_steps=num_steps)
    terminal_particle_proposal, terminal_log_density_proposal, log_weight_sum_proposal = _base_to_terminal(
        base_particle=base_particle_proposal,
        base_log_density=base_log_density_proposal,
        jko_step=jko_step,
        field_list=field_list,
        lam=lam,
        num_steps=num_steps)

    # Metropolis--Hastings
    log_alpha = log_weight_sum_proposal + base_log_density_proposal
    log_alpha = log_alpha - base_log_density - log_weight_sum_clone
    accept = torch.log(torch.rand(num_particles, device=device)) < log_alpha
    accept_col = accept.unsqueeze(-1)
    terminal_particle_clone = torch.where(accept_col, terminal_particle_proposal, terminal_particle_clone)
    terminal_log_density_clone = torch.where(accept, terminal_log_density_proposal, terminal_log_density_clone)

    rate = accept.float().mean().item()
    if verbose:
        print(f"accept {rate:5.1%}  step_size {mh_step_size:.3f}")

    return terminal_particle_clone, terminal_log_density_clone


@torch.no_grad()
def MetropolisHastingsLatentLangevin(
        dim: int,
        base_std: float,  
        jko_step: int,      
        field_list: List[WFRField],
        terminal_particle: torch.Tensor,
        lam: float,
        num_steps: int,
        mh_step_size: float,
        verbose: bool = False,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
    device = terminal_particle.device
    num_particles = terminal_particle.size(0)

    terminal_particle_clone = terminal_particle.clone()

    # from terminal to base 
    base_particle = _terminal_to_base(
        terminal_particle=terminal_particle_clone,
        jko_step=jko_step,
        field_list=field_list,
        num_steps=num_steps)
    # proposal in base space: Langevin
    def _base_score_fn(
            base_particle: torch.Tensor, 
            base_std: float
            ) -> torch.Tensor:
        return -base_particle / (base_std * base_std)
    score = _base_score_fn(base_particle=base_particle, base_std=base_std)
    perturbation = math.sqrt(2.0 * mh_step_size) * torch.randn_like(base_particle)
    base_particle_proposal = base_particle + mh_step_size * score + perturbation
    base_log_density = _log_density_gaussian_fn(dim=dim, particle=base_particle, std=base_std)
    base_log_density_proposal = _log_density_gaussian_fn(dim=dim, particle=base_particle_proposal, std=base_std)
    # proposal densities
    def _log_gaussian_density(
            particle: torch.Tensor,
            mean: torch.Tensor,
            variance: float
            ) -> torch.Tensor:
        diff = particle - mean
        return - 0.5 * (diff * diff).sum(-1) / variance
    
    score_proposal = _base_score_fn(base_particle=base_particle_proposal, base_std=base_std)
    proposal_density_proposal2current = _log_gaussian_density(
        particle=base_particle,
        mean=base_particle_proposal + mh_step_size * score_proposal,
        variance=2.0 * mh_step_size)
    proposal_density_current2proposal = _log_gaussian_density(
        particle=base_particle_proposal,
        mean=base_particle + mh_step_size * score,
        variance=2.0 * mh_step_size)
    # from base to terminal
    _, terminal_log_density_clone, log_weight_sum_clone = _base_to_terminal(
        base_particle=base_particle,
        base_log_density=base_log_density,
        jko_step=jko_step,
        field_list=field_list,
        lam=lam,
        num_steps=num_steps)
    terminal_particle_proposal, terminal_log_density_proposal, log_weight_sum_proposal = _base_to_terminal(
        base_particle=base_particle_proposal,
        base_log_density=base_log_density_proposal,
        jko_step=jko_step,
        field_list=field_list,
        lam=lam,
        num_steps=num_steps)

    # Metropolis--Hastings
    log_alpha = log_weight_sum_proposal + base_log_density_proposal + proposal_density_proposal2current
    log_alpha = log_alpha - base_log_density - log_weight_sum_clone - proposal_density_current2proposal
    accept = torch.log(torch.rand(num_particles, device=device)) < log_alpha
    accept_col = accept.unsqueeze(-1)
    terminal_particle_clone = torch.where(accept_col, terminal_particle_proposal, terminal_particle_clone)
    terminal_log_density_clone = torch.where(accept, terminal_log_density_proposal, terminal_log_density_clone)

    rate = accept.float().mean().item()
    if verbose:
        print(f"accept {rate:5.1%}  step_size {mh_step_size:.3f}")

    return terminal_particle_clone, terminal_log_density_clone


def _terminal_to_base(
        terminal_particle: torch.Tensor,
        jko_step: int,
        field_list: List[WFRField],
        num_steps: int,
        batch_size: Optional[int] = None,
        ) -> torch.Tensor:
    result = []
    for particle in _chunks(terminal_particle, batch_size):
        for idx in reversed(range(jko_step + 1)):
            particle, _, _ = field_list[idx].reverse_simulate(
                init_particle=particle, num_steps=num_steps,
                compute_divergence=False, compute_reaction=False)
        result.append(particle)
    return torch.cat(result)

def _base_to_terminal(
    base_particle: torch.Tensor,
    base_log_density: torch.Tensor,
    jko_step: int,
    field_list: List[WFRField],
    lam: float,
    num_steps: int,
    batch_size: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # base -> terminal: replay the fields in the same order as the forward pass.
    particles, densities, weights = [], [], []
    offset = 0
    for base in _chunks(base_particle, batch_size):
        particle = base
        density = base_log_density[offset:offset + len(base)]
        weight = base.new_zeros(len(base))
        for idx in range(jko_step + 1):
            particle, reaction, _, _, div = field_list[idx].simulate(
                init_particle=particle, log_mass=base.new_zeros(()), lam=lam,
                num_steps=num_steps, exact_div=True, create_graph=False,
                compute_action=False, compute_divergence=True, compute_reaction=True)
            density = density + reaction - div
            weight = weight + reaction
        particles.append(particle)
        densities.append(density)
        weights.append(weight)
        offset += len(base)
    return torch.cat(particles), torch.cat(densities), torch.cat(weights)


def _flow_log_density(
        terminal_particle: torch.Tensor,
        dim: int,
        base_std: float,
        jko_step: int,
        field_list: List[WFRField],
        num_steps: int,
        batch_size: Optional[int] = None,
        ) -> torch.Tensor:
    """ Log-density of a terminal particle under the trained flow.
    """
    result = []
    for endpoint in _chunks(terminal_particle, batch_size):
        particle = endpoint
        log_change = endpoint.new_zeros(len(endpoint))
        for idx in reversed(range(jko_step + 1)):
            particle, backward_reaction, forward_div = field_list[idx].reverse_simulate(
                init_particle=particle, 
                num_steps=num_steps,
                compute_divergence=True,
                compute_reaction=True)
            log_change = log_change - backward_reaction - forward_div
        result.append(_log_density_gaussian_fn(dim, particle, base_std) + log_change)
    return torch.cat(result)


def _log_density_gaussian_fn(
        dim: int,
        particle: torch.Tensor,
        std: float
        ) -> torch.Tensor:
    const = -0.5 * dim * math.log(2 * math.pi) - dim * math.log(std)
    log_density = const - 0.5 * (particle * particle).sum(-1) / std ** 2
    return log_density
    