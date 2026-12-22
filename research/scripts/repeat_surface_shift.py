"""Generate historical reference panels with variable mixtures of protein-positive states."""
import torch


def sample_states(counts):
    """Synthesize a new measurement of a common set of historical cells.

    Separate high and low expression relative to the typical negative cell. Vary
    assay sensitivity, dynamic range, capture efficiency and correlated background.
    Small amounts of mixing allow marker associations to differ across specimens.
    """
    batches, cells, features = counts.shape
    device = counts.device

    def noise(n, m):
        return torch.randn(batches, n, m, device=device)

    logged = torch.log1p(counts)
    center = logged.kthvalue(cells // 3, dim=1, keepdim=True).values
    upper = logged.kthvalue(int(cells * .97), dim=1, keepdim=True).values
    spread = (upper - center).clamp(min=.7)
    state = ((logged - center) / spread).clamp(-1., 1.3)
    # Continuous protein signal and discrete positive subpopulations both occur.
    gate = torch.sigmoid(10. * (state - .50 - .13 * noise(1, features)))
    signal = (.4 * state + .6 * gate).clamp_min(0.)
    mixing = noise(features, features) * .065
    background = (noise(1, features) * .95 + 2. + noise(1, 1) * .8).clamp(.05, 5.)
    amplitude = (spread * 1.25 + .95 * noise(1, features)).clamp(0, 5.2)
    latent = background + amplitude * signal + torch.bmm(signal, mixing)
    # Shared yield, antibody-specific noise and broadly correlated nonspecific binding.
    factor = noise(cells, 1) * (.25 + .20 * noise(1, features))
    efficiency = .23 * noise(cells, 1)
    error = .18 * noise(cells, features)
    measured = (latent + factor + efficiency + error).clamp(.02, 8.5).expm1()
    return torch.poisson(measured)
