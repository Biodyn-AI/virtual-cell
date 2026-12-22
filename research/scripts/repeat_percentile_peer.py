"""Learn how often each cell exceeds a peer from the same specimen."""
import torch
from torch import nn
from torch.nn import functional as F

from scripts.repeat_percentile_learning import Network, ranks


class Peer(nn.Module):
    """Score ordered cell pairs, giving half credit to a tie."""

    def __init__(self):
        super().__init__()
        direct = Network("direct")
        self.start, self.blocks, self.pool = direct.start, direct.blocks, direct.pool
        self.end = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 6 * 4))

    def components(self, x):
        """Return (a, t, u, v) for each visible cell and hidden marker."""
        if x.ndim != 3 or x.size(1) < 2 or x.size(2) != 6 or not x.is_floating_point():
            raise ValueError("Expected specimens with at least two cells and six visible counts")
        mid, tie = ranks(x)
        log = x.log1p()
        mean = log.mean(1, keepdim=True)
        sd = log.std(1, keepdim=True).clamp_min(.15)
        shifted = log - mean
        centered = shifted - shifted.mean(2, keepdim=True)
        fraction = (x > 0).float().mean(1, keepdim=True)
        h = self.start(torch.cat((log / 4, shifted, shifted / sd, centered, mid*2-1, tie,
                                  mean.expand_as(x)/4, sd.expand_as(x), fraction.expand_as(x)), 2))
        h = h + self.blocks[0](h)
        summary = torch.cat((h.mean(1, keepdim=True), h.std(1, keepdim=True)), 2)
        h = h + self.pool(summary)
        for block in self.blocks[1:]:
            h = h + block(h)
        return self.end(h).view(*x.shape, 4)

    @staticmethod
    def _logits(query, reference, interaction):
        # Broadcast scalar components, never the full cell embeddings.
        a, t, u, v = query.unsqueeze(2).unbind(-1)
        other, tie, left, right = reference.unsqueeze(1).unbind(-1)
        d = a - other
        if interaction:
            d = d + (u * right - v * left)
        return torch.stack((d, -d, t + tie), dim=1)

    @staticmethod
    def _midpoint(win, loss):
        # Equivalent to win + tie / 2. Equal logits give exactly 0.5, including self.
        return .5 + .5 * (win - loss).mean(2)

    def forward(self, x, *, interaction=True, chunk=128):
        """Average all peers, including self. Only the query axis is chunked."""
        if chunk < 1:
            raise ValueError("Expected a positive chunk size")
        cells = self.components(x)
        out = []
        for query in cells.split(chunk, dim=1):
            prob = self._logits(query, cells, interaction).softmax(1)
            out.append(self._midpoint(prob[:, 0], prob[:, 1]))
        return torch.cat(out, dim=1)

    def objective(self, x, y, peers, *, interaction=True):
        """Use one sampled peer set per person and all cells for the target midranks."""
        if (x.shape != y.shape or peers.ndim != 2 or peers.size(0) != len(x)
                or not peers.size(1) or peers.dtype != torch.long
                or peers.min() < 0 or peers.max() >= x.size(1)):
            raise ValueError("Expected matched outcomes and valid peer indices per person")
        cells = self.components(x)
        person = torch.arange(len(x), device=x.device)[:, None]
        logits = self._logits(cells, cells[person, peers], interaction)
        query = y.unsqueeze(2)
        reference = y[person, peers].unsqueeze(1)
        labels = torch.where(query > reference, 0, torch.where(query < reference, 1, 2))
        log_prob = F.log_softmax(logits, dim=1)
        estimate = self._midpoint(log_prob[:, 0].exp(), log_prob[:, 1].exp())
        target, _ = ranks(y)
        return F.mse_loss(estimate, target) + .01 * F.nll_loss(log_prob, labels)
