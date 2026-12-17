"""Per-site dictionaries of rank-1 atoms and the adapters that apply them."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class AtomPool(nn.Module):
    """Rank-1 atom dictionaries, one per injection site.

    Site ``l`` holds ``K`` factor pairs ``u_{l,k}`` (output width) and
    ``v_{l,k}`` (input width), shared by all degradations.
    """

    def __init__(
        self,
        num_layers: int,
        num_atoms: int,
        d_pairs: list[tuple[int, int]],
        topk: int,
        init_scale: float = 0.02,
    ) -> None:
        super().__init__()
        if len(d_pairs) != num_layers:
            raise ValueError(f'd_pairs length {len(d_pairs)} != num_layers {num_layers}')
        self.num_layers = num_layers
        self.num_atoms = num_atoms
        self.topk = min(topk, num_atoms)
        self.d_pairs = list(d_pairs)

        u_list: list[nn.Parameter] = []
        v_list: list[nn.Parameter] = []
        for d_in, d_out in d_pairs:
            u = torch.randn(num_atoms, d_out) * (init_scale / math.sqrt(d_out))
            v = torch.randn(num_atoms, d_in) * (init_scale / math.sqrt(d_in))
            u_list.append(nn.Parameter(u))
            v_list.append(nn.Parameter(v))
        self.U = nn.ParameterList(u_list)
        self.V = nn.ParameterList(v_list)

    def get(self, layer_idx: int) -> tuple[nn.Parameter, nn.Parameter]:
        return self.U[layer_idx], self.V[layer_idx]

    def top_coherence(self, layer_idx: int, num_pairs: int) -> torch.Tensor:
        """Largest absolute cosine similarities between the output factors of one site."""
        u = self.U[layer_idx]
        u_norm = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        similarity = (u_norm @ u_norm.t()).abs()
        upper = torch.triu(torch.ones_like(similarity, dtype=torch.bool), diagonal=1)
        pairs = similarity[upper]
        count = min(num_pairs, pairs.numel())
        if count == 0:
            return pairs.new_zeros(0)
        return torch.topk(pairs, k=count).values


class MoCRAAdapter(nn.Module):
    """Linear layer with a frame-conditioned sparse rank-1 update.

    ``y = W x + sum_k alpha_k * u_k (v_k^T x)`` over the top-r atoms selected by ``alpha``.
    """

    def __init__(self, base_linear: nn.Linear, atom_pool: AtomPool, layer_idx: int) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.atom_pool = atom_pool
        self.layer_idx = layer_idx
        d_in, d_out = atom_pool.d_pairs[layer_idx]
        if base_linear.in_features != d_in or base_linear.out_features != d_out:
            raise ValueError(
                f'Adapter layer {layer_idx} dims mismatch: pool=({d_in},{d_out}) '
                f'linear=({base_linear.in_features},{base_linear.out_features})'
            )

    def forward(self, x: torch.Tensor, alpha_l: torch.Tensor) -> torch.Tensor:
        y_base = self.base_linear(x)
        u, v = self.atom_pool.get(self.layer_idx)
        topk_values, topk_indices = torch.topk(alpha_l, k=self.atom_pool.topk, dim=-1)
        v_selected = v[topk_indices]
        u_selected = u[topk_indices]
        leading = x.shape[:-1]
        x_flat = x.reshape(leading[0], -1, x.shape[-1])
        projected = torch.einsum('nrd,nsd->nsr', v_selected, x_flat)
        projected = projected * topk_values.unsqueeze(1)
        delta = torch.einsum('nsr,nrm->nsm', projected, u_selected)
        return y_base + delta.view(*leading, u_selected.shape[-1])


__all__ = ['AtomPool', 'MoCRAAdapter']
