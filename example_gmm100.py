"""
Demo of the joint WFR-JKO sampler on the 100D GMM. 
"""

import os
from typing import cast, Callable, Tuple
import argparse
import itertools
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from WFRJKO.train import train
from WFRJKO.sample import sample
from WFRJKO.field import load_field_list
from WFRJKO.metrics import sliced_energy_distance, log_Z_estimator

torch.manual_seed(0)
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
# device = torch.device("cpu")

class GaussianMixtureTable1(torch.nn.Module):
    """Ten equally weighted Gaussians with U[-1, 1]^d means and covariance 0.01 I."""
    def __init__(
            self,
            device: torch.device,
            dim: int = 20,
            n_mixes: int = 10,
            std: float = 0.1,
            seed: int = 0,
            ) -> None:
        super(GaussianMixtureTable1, self).__init__()
        self.seed = seed
        self.n_mixes = n_mixes
        self.dim = dim

        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        mean = 2.0 * torch.rand((n_mixes, dim), generator=generator) - 1.0
        scale_tril = std * torch.eye(dim).unsqueeze(0).repeat(n_mixes, 1, 1)

        self.register_buffer("cat_probs", torch.full((n_mixes,), 1.0 / n_mixes))
        self.register_buffer("locs", mean)
        self.register_buffer("scale_trils", scale_tril)
        self.device = device
        self.to(self.device)

    @property
    def distribution(self):
        mix = torch.distributions.Categorical(
            probs=cast(torch.Tensor, self.cat_probs.to(self.device)))
        com = torch.distributions.MultivariateNormal(
            cast(torch.Tensor, self.locs.to(self.device)),
            scale_tril=cast(torch.Tensor, self.scale_trils.to(self.device)),
            validate_args=False)
        return torch.distributions.MixtureSameFamily(
            mixture_distribution=mix,
            component_distribution=com,
            validate_args=False)

    @property
    def first_two_distribution(self):
        mix = torch.distributions.Categorical(
            probs=cast(torch.Tensor, self.cat_probs.to(self.device)))
        com = torch.distributions.MultivariateNormal(
            cast(torch.Tensor, self.locs[:, :2].to(self.device)),
            scale_tril=cast(torch.Tensor, self.scale_trils[:, :2, :2].to(self.device)),
            validate_args=False)
        return torch.distributions.MixtureSameFamily(
            mixture_distribution=mix,
            component_distribution=com,
            validate_args=False)

    def log_prob(self, x: torch.Tensor):
        return self.distribution.log_prob(x)

    def log_prob_first_two(self, x: torch.Tensor):
        return self.first_two_distribution.log_prob(x)

    def sample(self, shape=(1,)):
        if isinstance(shape, int):
            shape = (shape,)
        return self.distribution.sample(shape)


def plot_scatter_contours(
        log_prob_fn: Callable[[torch.Tensor], torch.Tensor],
        device: torch.device,
        particles_truth: np.ndarray,
        particles_jko: np.ndarray,
        grid_width_num_points: int = 200,
        num_contour_levels: int = 50,
        log_prob_min: float = -1000.0,
        bounds: Tuple[float, float] = (-1.5, 1.5),
        s: float = 1.0,
        alpha: float = 0.3,
        fname=None,
        ) -> None:
    # Plot the exact two-coordinate marginal of the high-dimensional target.
    x_grid_dim1 = np.linspace(bounds[0], bounds[1], grid_width_num_points)
    x_grid_dim2 = x_grid_dim1
    x_points_list = list(itertools.product(x_grid_dim1, x_grid_dim2))
    x_points = torch.tensor(x_points_list, device=device, dtype=torch.float32)
    log_prob = log_prob_fn(x_points).cpu().detach()
    log_prob = torch.clamp_min(log_prob, log_prob_min)
    log_prob = log_prob.reshape((grid_width_num_points, grid_width_num_points))
    x_points_dim1 = x_points[:, 0].reshape(
        (grid_width_num_points, grid_width_num_points)).cpu().numpy()
    x_points_dim2 = x_points[:, 1].reshape(
        (grid_width_num_points, grid_width_num_points)).cpu().numpy()

    fig, axs = plt.subplots(1, 2, figsize=(11, 5))

    axs[0].contour(x_points_dim1, x_points_dim2, log_prob, levels=num_contour_levels)
    axs[0].scatter(
        particles_truth[:, 0], particles_truth[:, 1], s=s, alpha=alpha,
        color="blue", rasterized=True)
    axs[0].set_title("True samples (first two coordinates)")
    axs[0].set_xlim(bounds[0], bounds[1])
    axs[0].set_ylim(bounds[0], bounds[1])
    axs[0].grid(True, alpha=0.3)

    axs[1].contour(x_points_dim1, x_points_dim2, log_prob, levels=num_contour_levels)
    axs[1].scatter(
        particles_jko[:, 0], particles_jko[:, 1], s=s, alpha=alpha,
        color="blue", rasterized=True)
    axs[1].set_title("WFR-JKO samples (first two coordinates)")
    axs[1].set_xlim(bounds[0], bounds[1])
    axs[1].set_ylim(bounds[0], bounds[1])
    axs[1].grid(True, alpha=0.3)

    if fname is not None:
        plt.tight_layout()
        plt.savefig(fname, dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="WFR-JKO sampler demo on the 20D Gaussian mixture.")
    parser.add_argument(
        "--mode", choices=["train", "sample"], default="sample",
        help="train: fit and save the field networks; sample: load them and sample.")
    args = parser.parse_args()
    mode = args.mode

    # target distribution
    dim = 100
    target_distribution = GaussianMixtureTable1(
        device=device,
        dim=dim,
        n_mixes=10,
        std=0.1,
        seed=0)

    def energy_fn(z: torch.Tensor):
        return -target_distribution.log_prob(z)

    def target_score_fn(z: torch.Tensor):
        z_ = z.detach().requires_grad_(True)
        log_prob = target_distribution.log_prob(z_)
        grad = torch.autograd.grad(log_prob.sum(), z_)[0]
        return grad

    def true_samples(n):
        return target_distribution.sample(n)

    example_name = "GMM100"
    model_folder = os.path.join("./example", example_name)

    # ----------- WFR JKO scheme --------------
    # hyper-parameters
    num_particles_train = 200000
    num_particles_inference = 50000
    batch_size_inference = 10000
    num_jko_steps = 15
    jko_step_size = 0.0025
    step_size_increase = 2.0
    max_num_redo = 4
    max_step_size = 8.0 
    lam = 0.05
    base_std = 1.5
    velocity_arch = dict(hidden_dims=[256, 256, 256])
    reaction_arch = dict(hidden_dims=[256, 256, 256])
    num_steps = 10
    num_epochs = 50
    batch_size = 5000      
    learning_rate = 5e-3
    seed = 1234 
    ema_decay = None
    reaction_bound = 10.0
    density_probes = 10  
    mh_reuse_density = True  
    val_size = 5000  

    # -------- MH correction --------
    mh = "data_gaussian"
    mh_step_size = 0.015

    # without MH
    # mh = None

    # MH in data space: Gaussian
    # mh = "data_gaussian"
    # mh_step_size = 0.5

    # MH in data space: Langevin Monte Carlo
    # mh = "data_langevin"
    # mh_step_size = 1.0e-3

    # MH in latent space: Gaussian
    # mh = "latent_gaussian"
    # mh_step_size = 0.5

    # MH in latent space: Langevin
    # mh = "latent_langevin"
    # mh_step_size = 0.5
    # -------------------------------

    if mode == "train":
        t0 = time.time()
        field_list = train(
            energy_fn=energy_fn,
            dim=dim,
            num_particles=num_particles_train,
            base_std=base_std,
            num_jko_steps=num_jko_steps,
            jko_step_size=jko_step_size,
            step_size_increase=step_size_increase,
            max_num_redo=max_num_redo,
            max_step_size=max_step_size,
            lam=lam,
            velocity_arch=velocity_arch,
            reaction_arch=reaction_arch,
            num_steps=num_steps,
            num_epochs=num_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device=device,
            verbose=True,
            seed=seed,
            folder=model_folder,
            distribution_name=example_name,
            ema_decay=ema_decay,
            reaction_bound=reaction_bound,
            mh="data_gaussian",
            mh_step_size=0.03,
            target_score_fn=None,
            incremental_sampling=True,
            density_probes=density_probes,
            mh_reuse_density=mh_reuse_density,
            val_size=val_size,
            batch_size_inference=batch_size_inference)
        print(f"training {time.time()-t0:.0f}s")
    elif mode == "sample":
        field_list = load_field_list(
            folder=model_folder,
            example_name=example_name,
            num_jko_steps=num_jko_steps,
            dim=dim,
            velocity_arch=velocity_arch,
            reaction_arch=reaction_arch,
            device=device,
            reaction_bound=reaction_bound,
            density_probes=density_probes)
        t0 = time.time()
        particle, log_density, log_mass = sample(
            dim=dim,
            field_list=field_list,
            num_particles=num_particles_inference,
            base_std=base_std,
            num_jko_steps=num_jko_steps,
            lam=lam,
            num_steps=num_steps,
            mh=mh,
            mh_step_size=mh_step_size,
            target_score_fn=target_score_fn,
            device=device,
            verbose=True,
            mh_reuse_density=mh_reuse_density,
            batch_size=batch_size_inference)
        print(f"sampling {time.time()-t0:.0f}s")
        log_Z = log_Z_estimator(
            x=particle, 
            x_energy=-log_density, 
            target_energy=energy_fn, 
            log_mass=log_mass)
        print(f"log mass: {log_mass.item():.6f}")
        print(f"log Z estimate: {log_Z.item():.6f}")

        # metric
        num_projections = 10000
        true_particle = true_samples((num_particles_inference,))
        energy_distance = sliced_energy_distance(
            particle.detach(), true_particle, num_projections=num_projections)
        print(f"energy distance (lower=better): {energy_distance.item():.4e}")

        with torch.no_grad():
            means = cast(torch.Tensor, target_distribution.locs)
            labels = torch.cdist(particle, means).argmin(dim=1)

            for k in range(len(means)):
                xk = particle[labels == k]
                fraction = len(xk) / len(particle)

                if len(xk) < 2:
                    print(k, "fraction:", fraction, "insufficient samples")
                    continue

                mean_error = (xk.mean(0) - means[k]).square().mean().sqrt()
                std = xk.var(0, unbiased=False).mean().sqrt()

                print(k, "fraction:", fraction, "mean RMSE:", mean_error.item(), "std:", std.item())

        # visualization of the first two coordinates
        target_distribution.cpu()
        if mh == "data_gaussian":
            fname = os.path.join(model_folder, f"{example_name}_data_gaussian.pdf")
        elif mh == "data_langevin":
            fname = os.path.join(model_folder, f"{example_name}_data_langevin.pdf")
        elif mh == "latent_gaussian":
            fname = os.path.join(model_folder, f"{example_name}_latent_gaussian.pdf")
        elif mh == "latent_langevin":
            fname = os.path.join(model_folder, f"{example_name}_latent_langevin.pdf")
        else:
            fname = os.path.join(model_folder, f"{example_name}.pdf")
        plot_scatter_contours(
            log_prob_fn=target_distribution.log_prob_first_two,
            device=device,
            particles_truth=true_particle.cpu().numpy(),
            particles_jko=particle.detach().cpu().numpy(),
            bounds=(-1.5, 1.5),
            fname=fname)
    else:
        raise ValueError(f"invalid mode: {mode}")

