import torch
import math

def log_Z_estimator(x, x_energy, target_energy, log_mass):
    target_values = target_energy(x)
    log_ratio = x_energy - target_values
    return log_mass.reshape(()) + torch.logsumexp(log_ratio, dim=0) - math.log(x.size(0))


def energy_distance_1D(x, y):
    # 1D energy distance via cdf, see Szeleky 2002
    N = x.shape[1]
    M = y.shape[1]
    points, inds = torch.sort(torch.cat((x, y), 1))
    x_where = torch.where(inds < N, 1.0, 0.0).to(x.dtype)
    F_x = torch.cumsum(x_where, -1) / N
    y_where = torch.where(inds >= N, 1.0, 0.0).to(x.dtype)
    F_y = torch.cumsum(y_where, -1) / M
    mmd = torch.sum(
        ((F_x[:, :-1] - F_y[:, :-1]) ** 2) * (points[:, 1:] - points[:, :-1]), -1
    )
    return mmd


def compute_sliced_factor(d):
    # Compute the slicing constant within the negative distance kernel
    k = (d - 1) // 2
    fac = 1.0
    if (d - 1) % 2 == 0:
        for j in range(1, k + 1):
            fac = 2 * fac * j / (2 * j - 1)
    else:
        for j in range(1, k + 1):
            fac = fac * (2 * j + 1) / (2 * j)
        fac = fac * math.pi / 2
    return fac


def sliced_energy_distance(x, y, num_projections, sliced_factor=None):
    # Compute energy distance via slicing
    d = x.shape[1]
    if sliced_factor is None:
        sliced_factor = compute_sliced_factor(d)
    x = x.reshape(x.shape[0], -1)
    y = y.reshape(y.shape[0], -1)
    distance_sum = x.new_zeros(())
    for start in range(0, num_projections, 256):
        batch = min(256, num_projections - start)
        xi = torch.randn((batch, d), dtype=x.dtype, device=x.device)
        xi = xi / torch.sqrt(torch.sum(xi**2, -1, keepdim=True))
        xi = xi.unsqueeze(1)
        x_proj = torch.nn.functional.conv1d(x.reshape(1, 1, -1), xi, stride=d).reshape(batch, -1)
        y_proj = torch.nn.functional.conv1d(y.reshape(1, 1, -1), xi, stride=d).reshape(batch, -1)
        distance_sum = distance_sum + energy_distance_1D(x_proj, y_proj).sum()
    return distance_sum * sliced_factor / num_projections
