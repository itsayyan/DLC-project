"""The MLP architecture. The training loop is written out in notebooks/04_mlp.ipynb."""
import torch
from torch import nn


class MLP(nn.Module):
    """Feed-forward detector: [Linear -> ReLU -> Dropout] x len(hidden) -> Linear(1).

    The output is one logit per flow; sigmoid(logit) is the attack score.
    """

    def __init__(self, n_in, hidden=(128, 64), dropout=0.2):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict_scores(model, X, batch=65_536):
    """Attack probability for every row of a float32 numpy array."""
    model.eval()
    out = []
    for start in range(0, len(X), batch):
        xb = torch.from_numpy(X[start:start + batch])
        out.append(torch.sigmoid(model(xb)))
    return torch.cat(out).numpy()
