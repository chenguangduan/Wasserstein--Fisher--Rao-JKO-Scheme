from typing import Callable
import torch

from .field import WFRField


def wfr_jko_loss(
        field: WFRField,
        init_particle: torch.Tensor,
        init_log_density: torch.Tensor,
        log_mass: torch.Tensor,
        energy_fn: Callable[[torch.Tensor], torch.Tensor],
        jko_step_size: float,
        lam: float,
        num_steps: int,
        exact_div: bool = False,
        ) -> torch.Tensor:
    # simulate neural ODE
    terminal_phi, terminal_psi, terminal_action_velocity, terminal_action_reaction, int_div_velocity = field.simulate(
        init_particle=init_particle, 
        log_mass=log_mass, 
        lam=lam, 
        num_steps=num_steps,
        exact_div=exact_div, 
        create_graph=True,
        compute_action=True,
        compute_divergence=True,
        compute_reaction=True)
    terminal_weight = terminal_psi.exp()
    terminal_energy = energy_fn(terminal_phi)
    if terminal_energy.shape != terminal_weight.shape:
        raise ValueError("energy_fn must return one scalar per particle with shape (N,).")
    if not torch.isfinite(terminal_energy).all():
        raise FloatingPointError("energy_fn returned NaN or infinity.")

    kinetic_velocity = terminal_action_velocity.mean() / (2.0 * jko_step_size)
    kinetic_reaction = terminal_action_reaction.mean() / (2.0 * jko_step_size)
    terminal = init_log_density.detach() + (terminal_psi - log_mass) + terminal_energy - int_div_velocity - 1.0
    terminal = terminal_weight * terminal
    loss = kinetic_velocity + kinetic_reaction + terminal.mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite WFR-JKO loss; check energy, density, fields and step sizes.")
    return loss


