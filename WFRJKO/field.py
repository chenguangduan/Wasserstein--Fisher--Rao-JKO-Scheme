import os
from typing import Tuple, List, Optional, cast

import torch
import torch.nn as nn
from torch import Tensor
from torchdiffeq import odeint

from .nn import ArchConfig, build_net


def _trace(
    velocity: Tensor, 
    x: Tensor, 
    exact: bool, 
    create_graph: bool, 
    chunk_size: Optional[int] = None,
    num_probes: Optional[int] = None,
) -> Tensor:
    """Divergence of `velocity` w.r.t. `x`.

    exact=False: one-probe Hutchinson estimate (used in training).
    exact=True:  exact trace via `dim` vector-Jacobian products, unless
        `num_probes` is set and smaller than `dim`; then the mean of
        `num_probes` Rademacher (Hutchinson) probes is used instead. This is
        an unbiased, much cheaper estimate for the density bookkeeping in
        high dimensions (cost num_probes instead of dim backward passes).
    """
    if not velocity.requires_grad:
        return torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
    if exact and num_probes is not None and num_probes < x.shape[1]:
        noise = torch.empty((num_probes,) + tuple(x.shape), device=x.device, dtype=x.dtype)
        noise.bernoulli_(0.5).mul_(2).sub_(1)
        vjp = torch.autograd.grad(
            velocity, x, grad_outputs=noise, is_grads_batched=True,
            create_graph=create_graph, retain_graph=create_graph, allow_unused=True)[0]
        if vjp is None:
            return torch.zeros_like(x[:, 0])
        return (vjp * noise).sum(-1).mean(0)
    if not exact:
        rademacher_noise = torch.empty_like(x).bernoulli_(0.5).mul_(2).sub_(1)
        vjp = torch.autograd.grad(
            velocity, x, grad_outputs=rademacher_noise, create_graph=create_graph,
            retain_graph=create_graph, allow_unused=True)[0]
        if vjp is None:
            return torch.zeros_like(x[:, 0])
        else:
            return (vjp * rademacher_noise).sum(-1)
    dim = x.shape[1]
    if chunk_size is None:
        chunk_size = dim
    result = torch.zeros_like(x[:, 0])
    for start in range(0, dim, chunk_size):
        stop = min(start + chunk_size, dim)
        indices = torch.arange(start, stop, device=x.device)
        rows = torch.arange(stop - start, device=x.device)
        basis = torch.zeros(stop - start, dim, device=x.device, dtype=x.dtype)
        basis[rows, indices] = 1
        jac = torch.autograd.grad(
            velocity, x, grad_outputs=basis[:, None, :].expand(-1, x.shape[0], -1),
            is_grads_batched=True, create_graph=create_graph,
            retain_graph=create_graph or stop < dim, allow_unused=True)[0]
        if jac is not None:
            result = result + jac[rows, :, indices].sum(0)
    return result


class ODEfunc(nn.Module):
    def __init__(
        self,
        velocity_net: nn.Module,
        reaction_net: nn.Module,
        reaction_bound: Optional[float],
    ) -> None:
        super().__init__()
        self.velocity_net = velocity_net
        self.reaction_net = reaction_net
        self.reaction_bound = reaction_bound
        self.initialize(exact_div=True, create_graph=False)

    def initialize(
        self, 
        exact_div: bool, 
        create_graph: bool, 
        compute_action: bool = True, 
        compute_divergence: bool = True,
        compute_reaction: bool = True, 
        exact_div_chunk_size: Optional[int] = None,
        density_probes: Optional[int] = None,
    ) -> None:
        self.exact_div = exact_div
        self.density_probes = density_probes
        self.create_graph = create_graph
        self.compute_action = compute_action
        self.compute_divergence = compute_divergence
        self.compute_reaction = compute_reaction
        self.exact_div_chunk_size = exact_div_chunk_size

    def _evaluate_velocity(
        self, 
        t: Tensor, 
        x: Tensor
    ) -> Tensor:
        return self.velocity_net(t, x)

    def _evaluate_reaction(
        self, 
        t: Tensor, 
        x: Tensor
    ) -> Tensor:
        reaction = self.reaction_net(t, x).squeeze(-1)
        if self.reaction_bound is not None:
            reaction = self.reaction_bound * torch.tanh(reaction / self.reaction_bound)
        return reaction

    def forward(
        self,
        t: Tensor,
        states: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        x, psi = states[:2]
        with torch.set_grad_enabled(self.create_graph or self.compute_divergence):
            if self.compute_divergence and not x.requires_grad:
                x = x.detach().requires_grad_(True)
            # velocity
            velocity = self._evaluate_velocity(t, x) 
            # divergence velocity
            if self.compute_divergence:
                div_velocity = _trace(
                    velocity=velocity, x=x, exact=self.exact_div,
                    create_graph=self.create_graph,
                    chunk_size=self.exact_div_chunk_size,
                    num_probes=self.density_probes)
            else: 
                div_velocity = torch.zeros_like(psi)
        with torch.set_grad_enabled(self.create_graph):
            # reaction
            if self.compute_reaction:
                reaction = self._evaluate_reaction(t, x)
            else:
                reaction = torch.zeros_like(psi)
            # action
            if self.compute_action:
                weight = psi.exp()
                action_rate_velocity = weight * velocity.square().sum(-1)
                action_rate_reaction = weight * reaction.square()
            else:
                action_rate_velocity = torch.zeros_like(psi)
                action_rate_reaction = torch.zeros_like(psi)
        # result
        result = (velocity, reaction, action_rate_velocity, action_rate_reaction, div_velocity)
        if self.create_graph:
            return result
        else:
            result_detach = tuple(value.detach() for value in result)
            return cast(Tuple[Tensor, Tensor, Tensor, Tensor, Tensor], result_detach)
            

class WFRField(nn.Module):
    def __init__(
        self,
        input_dim: int,
        velocity_arch: ArchConfig,
        reaction_arch: Optional[ArchConfig] = None,
        reaction_bound: Optional[float] = None,
        exact_div_chunk_size: Optional[int] = None,
        density_probes: Optional[int] = None,
    ) -> None:
        """velocity_arch / reaction_arch: network configs, see WFRJKO.nn.build_net.
        If reaction_arch is None, the reaction network uses velocity_arch.

        density_probes: if set (and < input_dim), the divergence used for the
        density bookkeeping (sampling, MH) is a `density_probes`-probe
        Hutchinson estimate instead of the exact trace. None = exact."""
        super().__init__()
        if reaction_bound is not None and reaction_bound <= 0:
            raise ValueError("reaction_bound must be positive or None.")
        if reaction_arch is None:
            reaction_arch = velocity_arch
        self.velocity_net = build_net(input_dim, input_dim, velocity_arch)
        self.reaction_net = build_net(input_dim, 1, reaction_arch)
        self.reaction_bound = reaction_bound
        self.exact_div_chunk_size = exact_div_chunk_size
        self.density_probes = density_probes
        self.odefunc = ODEfunc(
            velocity_net=self.velocity_net, 
            reaction_net=self.reaction_net, 
            reaction_bound=self.reaction_bound)

    def _solve(
        self, 
        init_particle: Tensor, 
        log_mass: Tensor, 
        num_steps: int, 
        reverse: bool,
        exact_div: bool, 
        create_graph: bool, 
        compute_action: bool, 
        compute_divergence: bool,
        compute_reaction: bool,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        self.odefunc.initialize(
            exact_div=exact_div,
            create_graph=create_graph,
            compute_action=compute_action,
            compute_divergence=compute_divergence,
            compute_reaction=compute_reaction,
            exact_div_chunk_size=self.exact_div_chunk_size,
            density_probes=self.density_probes)
        with torch.set_grad_enabled(create_graph):
            init_phi = init_particle if create_graph else init_particle.detach()
            init_psi = log_mass.reshape(()).expand(init_particle.size(0))
            zero = torch.zeros_like(init_psi)
            times = init_particle.new_tensor([1.0, 0.0] if reverse else [0.0, 1.0])
            init_states = (init_phi, init_psi, zero, zero, zero)
            states = odeint(
                self.odefunc, init_states, times,
                method="rk4", options={"step_size": 1.0 / num_steps})
            return tuple(state[-1] for state in states)

    
    def simulate(
        self,
        init_particle: Tensor,
        log_mass: Tensor,
        lam: float,
        num_steps: int,
        exact_div: bool,
        create_graph: bool,
        compute_action: bool, 
        compute_divergence: bool,
        compute_reaction: bool,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        terminal_phi, terminal_psi, terminal_action_velocity, terminal_action_reaction, int_div_velocity = self._solve(
            init_particle=init_particle,
            log_mass=log_mass,
            num_steps=num_steps,
            reverse=False,
            exact_div=exact_div,
            create_graph=create_graph,
            compute_action=compute_action,
            compute_divergence=compute_divergence,
            compute_reaction=compute_reaction)
        with torch.set_grad_enabled(create_graph):
            terminal_action_reaction = terminal_action_reaction / lam
        return terminal_phi, terminal_psi, terminal_action_velocity, terminal_action_reaction, int_div_velocity

    def reverse_simulate(
        self,
        init_particle: Tensor,
        num_steps: int,
        compute_divergence: bool,
        compute_reaction: bool,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        log_mass = init_particle.new_zeros(())
        terminal_phi, terminal_psi, _, _, int_div_velocity = self._solve(
            init_particle=init_particle,
            log_mass=log_mass,
            num_steps=num_steps,
            reverse=True,
            exact_div=True,
            create_graph=False,
            compute_action=False,
            compute_divergence=compute_divergence,
            compute_reaction=compute_reaction)
        return terminal_phi, terminal_psi, -int_div_velocity
    

def load_field_list(
        folder: str,
        example_name: str,
        num_jko_steps: int,
        dim: int,
        device: torch.device,
        velocity_arch: ArchConfig,
        reaction_arch: Optional[ArchConfig] = None,
        reaction_bound: Optional[float] = None,
        density_probes: Optional[int] = None,
        ) -> List[WFRField]:
    field_list: List[WFRField] = []
    for k in range(num_jko_steps):
        path = os.path.join(folder, f"{example_name}_field_{k+1}.pt")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found; run the example with --mode train first.")
        field = WFRField(input_dim=dim, velocity_arch=velocity_arch, reaction_arch=reaction_arch,
                         reaction_bound=reaction_bound, density_probes=density_probes).to(device)
        field.load_state_dict(torch.load(path, map_location=device))
        field.eval()
        field_list.append(field)
    print(f"loaded {len(field_list)} fields from {folder}/{example_name}.field*.pt")
    return field_list

