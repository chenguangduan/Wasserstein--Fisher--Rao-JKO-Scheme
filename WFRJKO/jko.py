from typing import Callable, Optional, Tuple
import math
import torch

from .field import WFRField
from .loss import wfr_jko_loss


class ModelEMA:
    def __init__(
            self, 
            model: torch.nn.Module, 
            decay: float
            ) -> None:
        self.decay = decay
        self.num_updates = 0
        self.shadow = {name: param.detach().clone()
                       for name, param in model.named_parameters()}
        self.buffers = {name: buf.detach().clone()
                        for name, buf in model.named_buffers()}

    @torch.no_grad()
    def update(
            self, 
            model: torch.nn.Module
            ) -> None:
        self.num_updates += 1
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        for name, param in model.named_parameters():
            self.shadow[name].mul_(decay).add_(param.detach(), alpha=1 - decay)
        for name, buf in model.named_buffers():
            self.buffers[name].copy_(buf.detach())

    @torch.no_grad()
    def copy_to(
            self, 
            model: torch.nn.Module
            ) -> None:
        for name, param in model.named_parameters():
            param.copy_(self.shadow[name])
        for name, buf in model.named_buffers():
            buf.copy_(self.buffers[name])


def train_jko_step(
        field: WFRField,
        init_particle: torch.Tensor,
        init_log_density: torch.Tensor,
        log_mass: torch.Tensor,
        energy_fn: Callable[[torch.Tensor], torch.Tensor],
        jko_step_size: float,
        lam: float,
        num_steps: int,
        num_epochs: int,
        batch_size: int,
        learning_rate: float,
        verbose: bool,
        ema_decay: Optional[float] = 0.999,
        microbatch_size: Optional[int] = None,
        val_size: int = 0,
        ) -> WFRField:
    """val_size > 0: hold out `val_size` random particles and report the loss on
    them after every epoch (only for monitoring, e.g. under-/over-fitting)."""
    particles, log_density = init_particle.detach(), init_log_density.detach()
    particles_val = log_density_val = None
    if val_size > 0:
        perm = torch.randperm(particles.size(0), device=particles.device)
        particles_val, log_density_val = particles[perm[:val_size]], log_density[perm[:val_size]]
        particles, log_density = particles[perm[val_size:]], log_density[perm[val_size:]]
        init_particle = particles
    num_particles = init_particle.size(0)
    batch_size = min(batch_size, num_particles)
    microbatch_size = microbatch_size or batch_size
    field.train()
    ema = ModelEMA(field, decay=ema_decay) if ema_decay else None
    optimizer = torch.optim.Adam(field.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, 
        T_max=num_epochs * math.ceil(num_particles / batch_size), 
        eta_min=0.1 * learning_rate)

    log_mass_loss = torch.zeros_like(log_mass)

    for epoch in range(num_epochs):
        order = torch.randperm(num_particles, device=particles.device)
        epoch_loss = particles.new_zeros(())
        for start in range(0, num_particles, batch_size):
            idx = order[start:start + batch_size]
            batch_particle, batch_log_density = particles[idx], log_density[idx]
            optimizer.zero_grad(set_to_none=True)
            # accumulate gradients
            for offset in range(0, len(idx), microbatch_size):
                chunk = slice(offset, offset + microbatch_size)
                loss = wfr_jko_loss(
                    field=field,
                    init_particle=batch_particle[chunk],
                    init_log_density=batch_log_density[chunk],
                    energy_fn=energy_fn,
                    jko_step_size=jko_step_size,
                    lam=lam,
                    num_steps=num_steps,
                    log_mass=log_mass_loss)
                size = len(batch_particle[chunk])
                (loss * (size / len(idx))).backward()
                epoch_loss += loss.detach() * size 
            # check float 
            finite = torch.stack([p.grad.isfinite().all() for p in field.parameters() if p.grad is not None]).all()
            if not finite:
                raise FloatingPointError("Non-finite parameter gradient; reduce step size or reaction bound.")
            # update 
            optimizer.step()
            scheduler.step()
            if ema is not None:
                ema.update(field)
        if verbose:
            msg = f"Epoch {epoch + 1:3d}/{num_epochs:3d} -- Loss {(epoch_loss / num_particles).item():>6.4e}"
            if particles_val is not None:
                val_loss = wfr_jko_loss(
                    field=field, init_particle=particles_val, init_log_density=log_density_val,
                    energy_fn=energy_fn, jko_step_size=jko_step_size, lam=lam,
                    num_steps=num_steps, log_mass=log_mass_loss)
                msg += f" -- Val Loss {val_loss.item():>6.4e}"
            print(msg)
    if ema is not None:
        ema.copy_to(field)
    return field


@torch.no_grad()
def run_jko_step(
    field: WFRField,
    init_particle: torch.Tensor,
    log_init_density: torch.Tensor,
    init_log_mass: torch.Tensor,
    lam: float,
    num_steps: int,
    resample: bool,
    batch_size: Optional[int] = None,
    verbose: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_particles = len(init_particle)
    outputs = []
    for chunk in init_particle.split(batch_size or num_particles):
        terminal_phi, terminal_psi, _, _, int_div_velocity = field.simulate(
            init_particle=chunk,
            log_mass=init_log_mass, 
            lam=lam, 
            num_steps=num_steps,
            exact_div=True, 
            create_graph=False,
            compute_action=False,
            compute_divergence=True,
            compute_reaction=True)
        outputs.append((terminal_phi, terminal_psi, int_div_velocity))
    terminal_phi, terminal_psi, int_div_velocity = (torch.cat(parts) for parts in zip(*outputs))
    if not all(torch.isfinite(t).all() for t in (terminal_phi, terminal_psi, int_div_velocity)):
        raise FloatingPointError("Non-finite flow state. Increase ODE resolution or reduce field magnitude.")
    log_weight = terminal_psi - init_log_mass
    log_mass = torch.logsumexp(terminal_psi, 0) - math.log(num_particles)
    log_density = log_init_density + log_weight - int_div_velocity
    weights = torch.softmax(log_weight, dim=0)
    ess = weights.square().sum().reciprocal()
    if verbose:
        print(f"ESS {ess.item():.1f}/{num_particles}, log mass {log_mass.item():+.6f}")
    # resample every step
    if resample:
        idx = _systematic_resample(weights)
        return terminal_phi[idx].detach(), log_density[idx].detach(), log_mass.detach()
    return terminal_phi.detach(), log_density.detach(), log_mass.detach()


def _systematic_resample(weight: torch.Tensor) -> torch.Tensor:
    """Low-variance systematic resampling of a categorical weight vector.
    """
    dtype = torch.float64
    precise_weight = weight.to(dtype)
    cumulative = torch.cumsum(precise_weight / precise_weight.sum(), dim=0)
    cumulative[-1] = 1.0
    offset = torch.rand((), device=weight.device, dtype=dtype)
    num_particles = weight.shape[0]
    positions = (torch.arange(num_particles, device=weight.device, dtype=dtype) + offset) / num_particles
    return torch.searchsorted(cumulative, positions, right=True).clamp_max(num_particles - 1)



