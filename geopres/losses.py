"""Loss functions used to train a GeoPres projection.

All functions are pure PyTorch and work on a single batch of embeddings:

- ``low_dim_embeddings``: batch projected by the linear map, shape ``(m, k)``
- ``high_dim_embeddings``: same batch in the original space, shape ``(m, n)``

The main loss is the positional (Euclidean distance preservation) loss of
Equation 1 in the paper. The angular and Spearman losses are the alternatives
studied in the appendix. ``torchsort`` is only needed for the Spearman losses
and is imported lazily, so it is an optional dependency.
"""

import torch


def compute_positional_loss(
    low_dim_embeddings: torch.Tensor,
    high_dim_embeddings: torch.Tensor,
) -> torch.Tensor:
    """Pairwise Euclidean distance preservation loss (the main GeoPres loss).

    L = (1 / n) * sum_{i<j} (d_low(x_i, x_j) - d_high(x_i, x_j))^2
    """
    low_dim_dist = torch.cdist(low_dim_embeddings, low_dim_embeddings, p=2)
    high_dim_dist = torch.cdist(high_dim_embeddings, high_dim_embeddings, p=2)

    n = low_dim_dist.size(0)
    triu_indices = torch.triu_indices(
        n, n, offset=1, device=low_dim_embeddings.device
    )

    low_d = low_dim_dist[triu_indices[0], triu_indices[1]]
    high_d = high_dim_dist[triu_indices[0], triu_indices[1]]

    return (low_d - high_d).pow(2).mean()


def compute_angular_loss(
    low_dim_embeddings: torch.Tensor,
    high_dim_embeddings: torch.Tensor,
) -> torch.Tensor:
    """Pairwise cosine similarity preservation loss."""
    low_dim_embeddings = torch.nn.functional.normalize(low_dim_embeddings, p=2, dim=1)
    high_dim_embeddings = torch.nn.functional.normalize(high_dim_embeddings, p=2, dim=1)

    low_dim_sim = torch.mm(low_dim_embeddings, low_dim_embeddings.t())
    high_dim_sim = torch.mm(high_dim_embeddings, high_dim_embeddings.t())

    n = low_dim_sim.size(0)
    triu_indices = torch.triu_indices(n, n, offset=1, device=low_dim_embeddings.device)

    low_dim_sim_upper = low_dim_sim[triu_indices[0], triu_indices[1]]
    high_dim_sim_upper = high_dim_sim[triu_indices[0], triu_indices[1]]

    return (low_dim_sim_upper - high_dim_sim_upper).pow(2).mean()


# --- Spearman rank losses (appendix) ---

def _import_torchsort():
    try:
        import torchsort
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "The Spearman losses need the optional 'torchsort' package. "
            "Install it with `pip install torchsort` (or `pip install geopres[spearman]`). "
            "The default GeoPres loss does not need it."
        ) from exc
    return torchsort


def spearmanr_differentiable(
    pred: torch.Tensor,
    target: torch.Tensor,
    **kw,
):
    """Differentiable Spearman correlation over all off-diagonal pairs."""
    torchsort = _import_torchsort()

    n = target.size(0)
    triu_indices = torch.triu_indices(n, n, offset=1, device=target.device)
    pred = pred[triu_indices[0], triu_indices[1]]
    target = target[triu_indices[0], triu_indices[1]]
    pred = pred.unsqueeze(0)
    target = target.unsqueeze(0)

    pred_ranks = torchsort.soft_rank(pred, **kw)
    target_ranks = torchsort.soft_rank(target, **kw)

    pred_ranks = pred_ranks - pred_ranks.mean()
    pred_ranks = pred_ranks / pred_ranks.norm()
    target_ranks = target_ranks - target_ranks.mean()
    target_ranks = target_ranks / target_ranks.norm()
    return (pred_ranks * target_ranks).sum()


def spearmanr_differentiable_local(
    pred: torch.Tensor,
    target: torch.Tensor,
    **kw,
) -> torch.Tensor:
    """Differentiable Spearman correlation, computed per row of the similarity matrix."""
    torchsort = _import_torchsort()

    n = pred.shape[0]
    m = n - 1

    mask = ~torch.eye(n, dtype=torch.bool, device=pred.device)
    pred_offdiag = pred[mask].reshape(n, m)
    target_offdiag = target[mask].reshape(n, m)

    target_soft_ranks = torchsort.soft_rank(target_offdiag, **kw)

    pred_ranks = torchsort.soft_rank(pred_offdiag, **kw)

    pred_centered = pred_ranks - pred_ranks.mean(dim=1, keepdim=True)
    target_centered = target_soft_ranks - target_soft_ranks.mean(dim=1, keepdim=True)

    cov = (pred_centered * target_centered).sum(dim=1)
    pred_var = pred_centered.pow(2).sum(dim=1)
    target_var = target_centered.pow(2).sum(dim=1)

    eps = 1e-8
    row_correlations = cov / (torch.sqrt(pred_var * target_var) + eps)

    return row_correlations.mean()


def compute_spearman_loss(
    low_dim_embeddings: torch.Tensor,
    high_dim_embeddings: torch.Tensor,
    local_or_global: str = "local",
    training: bool = False,
) -> torch.Tensor:
    """Spearman rank correlation loss between cosine similarity rankings."""
    low_dim_embeddings = torch.nn.functional.normalize(low_dim_embeddings, p=2, dim=1)
    high_dim_embeddings = torch.nn.functional.normalize(high_dim_embeddings, p=2, dim=1)

    low_dim_sim = torch.mm(low_dim_embeddings, low_dim_embeddings.t())
    high_dim_sim = torch.mm(high_dim_embeddings, high_dim_embeddings.t())

    with torch.set_grad_enabled(training):
        if local_or_global == "local":
            return 1.0 - spearmanr_differentiable_local(low_dim_sim, high_dim_sim)
        return 1.0 - spearmanr_differentiable(low_dim_sim, high_dim_sim)


def geopres_loss(
    low_dim_embeddings: torch.Tensor,
    high_dim_embeddings: torch.Tensor,
    positional_loss_factor: float = 1.0,
    spearman: bool = False,
    spearman_local_or_global: str = "local",
    training: bool = True,
) -> torch.Tensor:
    """The loss that GeoPres actually optimizes.

    ``positional_loss_factor=1.0`` (the paper default) is the plain positional
    loss. Smaller values mix in the angular loss. ``spearman=True`` replaces
    both with the Spearman rank loss.
    """
    if spearman:
        return compute_spearman_loss(
            low_dim_embeddings=low_dim_embeddings,
            high_dim_embeddings=high_dim_embeddings,
            local_or_global=spearman_local_or_global,
            training=training,
        )

    loss = torch.zeros((), device=low_dim_embeddings.device)
    if positional_loss_factor > 0:
        loss = loss + positional_loss_factor * compute_positional_loss(
            low_dim_embeddings=low_dim_embeddings,
            high_dim_embeddings=high_dim_embeddings,
        )
    if positional_loss_factor < 1:
        loss = loss + (1 - positional_loss_factor) * compute_angular_loss(
            low_dim_embeddings=low_dim_embeddings,
            high_dim_embeddings=high_dim_embeddings,
        )
    return loss
