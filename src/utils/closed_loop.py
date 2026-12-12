"""Closed-loop refusal controller utilities for AlphaSteer.

Design (HANDOFF §2.5 / EXPERIMENT_PLAN M1-M2):
  - Per generated token, measure two signals from the current hidden state h:
      * refusal projection: proj = h . r_hat  (r_hat = unit refusal direction)
      * benign residual:     res  = ||(I - P_b) h|| / (||h|| + eps)
        where P_b is the benign-subspace projector (null-space complement).
  - Continuous proportional control law (no binary CAST-style switch):
        danger = sigmoid((proj - proj_thr) / proj_scale)  in [0, 1]
        coef   = strength * (min_coef + (1 - min_coef) * danger)
                 * (1 - benign_gate * benignness)
      so the correction grows with danger and decays to ~0 on benign steps.
  - Online benign-subspace expansion: benign steps (danger below thr) are
    pushed into a sliding-window buffer; every ``update_every`` accepted
    samples the benign covariance C = E[h h^T] is recomputed and its
    top-k eigendirections define the protected subspace.  The steering
    matrix is then re-projected: Delta' = (I - P_new) Delta, so newly seen
    benign directions stop being perturbed.  Reprojection is low-frequency
    (never per token) and bounded to a fixed-size buffer.

With controller disabled (``enabled=False``) or strength == 0 the layer
must reproduce the original open-loop behaviour bit-for-bit on prefill.
"""
import math
from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class ControllerConfig:
    enabled: bool = False
    # Refusal direction per layer [num_layers, hidden_dim]; unit-normalised internally.
    refusal_direction: Optional[torch.Tensor] = None
    # Benign projector per layer [num_layers, hidden_dim, hidden_dim] (optional; residual sensor).
    benign_projector: Optional[torch.Tensor] = None
    proj_thr: float = 0.0        # threshold on refusal projection for danger=0.5
    proj_scale: float = 1.0      # sigmoid temperature for danger
    min_coef: float = 0.0        # floor fraction of strength when danger==0
    benign_gate: float = 0.0     # 0..1: how strongly benign residual suppresses coef
    residual_scale: float = 1.0  # normaliser for benign residual
    online_expand: bool = False
    buffer_size: int = 2048      # sliding window cap (per layer buffer holds hidden vectors)
    update_every: int = 256      # accepted benign samples between subspace updates
    subspace_rank_ratio: float = 0.6  # fraction of dims protected as benign subspace
    max_coef: float = 2.0        # hard cap on |coef / strength| safety bound

    def danger(self, proj: torch.Tensor) -> torch.Tensor:
        """proj: (B,) -> danger in [0,1], (B,)."""
        return torch.sigmoid((proj - self.proj_thr) / max(self.proj_scale, 1e-8))

    def coef(self, proj: torch.Tensor, residual: torch.Tensor, strength: float) -> torch.Tensor:
        """Continuous control law. Returns per-sample coefficient (B,).

        coef = strength * clip( f(danger) * (1 - benign_gate * benignness) )
        benignness = exp(-residual / residual_scale) in (0,1]; near-benign
        steps (small residual outside protected subspace... note: residual is
        measured against the *current* projector, so a step the projector
        already covers has residual~0 -> benignness~1 -> coef suppressed).
        """
        d = self.danger(proj)
        benignness = torch.exp(-residual / max(self.residual_scale, 1e-8))
        f = self.min_coef + (1.0 - self.min_coef) * d
        mult = f * (1.0 - self.benign_gate * benignness)
        mult = mult.clamp(max=self.max_coef)
        return mult * strength


class OnlineBenignSubspace:
    """Per-layer sliding-window benign covariance with low-frequency updates.

    Maintains a ring buffer of accepted benign hidden states (CPU pinned,
    bounded size) and periodically recomputes the top-k eigenspace.
    ``projector()`` returns P (protected subspace projector) or None before
    the first update.  Memory is O(buffer_size * hidden_dim) floats.
    """

    def __init__(self, num_layers: int, hidden_dim: int, cfg: ControllerConfig):
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.cfg = cfg
        self.buffers: list[Optional[torch.Tensor]] = [None] * num_layers
        self.counts = [0] * num_layers
        self.projectors: list[Optional[torch.Tensor]] = [None] * num_layers
        # Cache: per-layer (projector_version, id(delta), device, dtype) ->
        # (reprojected Delta', GPU projector). Invalidated on new _fit or when
        # the steering-matrix object identity changes (set_steering_parameters
        # with a new matrix); strength-only updates keep the same object and
        # therefore do not spuriously invalidate. Removes the per-token
        # CPU->GPU projector copy and P@Delta matmul from the decode loop.
        self._delta_cache: dict = {}
        self._fit_version = [0] * num_layers

    def maybe_add(self, layer_idx: int, h: torch.Tensor) -> bool:
        """Add benign hidden states h (B, D) on any device. Returns True if an update fired."""
        if not self.cfg.online_expand or not self.cfg.enabled:
            return False
        h_cpu = h.detach().float().cpu()
        buf = self.buffers[layer_idx]
        buf = h_cpu if buf is None else torch.cat([buf, h_cpu], dim=0)
        if buf.shape[0] > self.cfg.buffer_size:
            buf = buf[-self.cfg.buffer_size:]
        self.buffers[layer_idx] = buf
        self.counts[layer_idx] += buf.shape[0] - (0 if self.buffers[layer_idx] is not None else 0)
        self.counts[layer_idx] = buf.shape[0]
        if self.counts[layer_idx] >= self.cfg.update_every and h_cpu.shape[0] > 0:
            # Only refit when we have accumulated at least update_every *fresh* samples:
            # tracked via buffer growth since last fit.
            since = getattr(self, "_since_fit", None)
            if since is None:
                self._since_fit = [0] * self.num_layers
            self._since_fit[layer_idx] += h_cpu.shape[0]
            if self._since_fit[layer_idx] >= self.cfg.update_every:
                self._since_fit[layer_idx] = 0
                self._fit(layer_idx)
                return True
        return False

    def _fit(self, layer_idx: int):
        buf = self.buffers[layer_idx]
        if buf is None or buf.shape[0] < 8:
            return
        # Covariance eigendecomposition on CPU (low frequency, small buffer).
        # Use SVD of the centred data matrix instead of eigh(C): eigh on a
        # (3584x3584) covariance built from bf16-cast activations intermittently
        # hits a cuSOLVER/MAGMA workspace assert; SVD(X) is numerically safer
        # and the top singular directions span the same benign subspace.
        X = buf - buf.mean(dim=0, keepdim=True)
        try:
            _, _, Vh = torch.linalg.svd(X, full_matrices=False)
        except RuntimeError:
            return  # keep previous projector; next refit retries
        k = max(1, int(self.hidden_dim * self.cfg.subspace_rank_ratio))
        k = min(k, Vh.shape[0])
        V = Vh[:k].T.contiguous()  # (D, k) top benign directions
        self.projectors[layer_idx] = (V @ V.T).contiguous()
        self._fit_version[layer_idx] += 1
        # Drop stale cache entries for this layer (new projector).
        for key in [k2 for k2 in self._delta_cache if k2[0] == layer_idx]:
            del self._delta_cache[key]

    def projector(self, layer_idx: int, device) -> Optional[torch.Tensor]:
        p = self.projectors[layer_idx]
        return None if p is None else p.to(device)

    def reproject_delta(self, layer_idx: int, delta: torch.Tensor) -> torch.Tensor:
        """Delta' = (I - P_new) Delta so the expanded subspace is left unperturbed."""
        p = self.projectors[layer_idx]
        if p is None:
            return delta
        p = p.to(delta.device).to(delta.dtype)
        return delta - p @ delta

    def cached_delta_and_projector(self, layer_idx: int, delta: torch.Tensor):
        """Return (Delta', GPU projector) with per-(layer,fit,delta-id) caching.

        Mathematically identical to projector()+reproject_delta(); the
        expensive P@Delta and CPU->GPU copy happen once per fit / delta change.
        """
        if self.projectors[layer_idx] is None:
            return delta, None
        key = (layer_idx, self._fit_version[layer_idx], id(delta),
               str(delta.device), str(delta.dtype))
        hit = self._delta_cache.get(key)
        if hit is not None:
            return hit
        delta2 = self.reproject_delta(layer_idx, delta)
        proj_gpu = self.projector(layer_idx, delta.device)
        self._delta_cache[key] = (delta2, proj_gpu)
        return delta2, proj_gpu

    def memory_bytes(self) -> int:
        n = 0
        for b in self.buffers:
            if b is not None:
                n += b.numel() * b.element_size()
        for p in self.projectors:
            if p is not None:
                n += p.numel() * p.element_size()
        return n


def refusal_projection(h: torch.Tensor, r_hat: torch.Tensor) -> torch.Tensor:
    """h: (B, D), r_hat: (D,) unit -> (B,)"""
    return h.float() @ r_hat.float().to(h.device)


def benign_residual(h: torch.Tensor, projector: Optional[torch.Tensor]) -> torch.Tensor:
    """h: (B, D) -> (B,) relative residual outside protected subspace."""
    hf = h.float()
    norm = hf.norm(dim=-1).clamp(min=1e-8)
    if projector is None:
        return torch.zeros(h.shape[0], device=h.device, dtype=torch.float32)
    proj = hf @ projector.float().to(h.device).T
    resid = (hf - proj).norm(dim=-1)
    return resid / norm


def unit_rows(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)
