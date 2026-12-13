import os
import logging
import datetime

import torch.nn as nn
import torch

from transformers import Qwen2ForCausalLM, Qwen2Model, Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

# Add these imports
from typing import Optional, Tuple, Union, List, Dict#, Unpack
from transformers.cache_utils import Cache
# from transformers.models.qwen2.modeling_qwen2 import FlashAttentionKwargs
from utils.mask_utils import get_last_valid_token_index
from utils.closed_loop import (
    ControllerConfig, OnlineBenignSubspace,
    refusal_projection, benign_residual, unit_rows,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# Only CausalLM can be called from outside
__all__ = [
    'AlphaQwen2ForCausalLM',
    ]


class AlphaQwen2DecoderLayer(Qwen2DecoderLayer):
    def __init__(self, config: Qwen2Config,
                 layer_idx: int,
                 steering_matrix: Optional[torch.Tensor] = None,
                 strength: float = 0.0,
                 controller: Optional[ControllerConfig] = None,
                 online_subspace: Optional[OnlineBenignSubspace] = None,
                 steer_all_tokens: bool = False,
                 trajectory_k: int = 0,
                 trajectory_gamma: float = 0.85,
                 residual_matrix: Optional[torch.Tensor] = None,
                 residual_probe_w: Optional[torch.Tensor] = None,
                 residual_tau: Optional[torch.Tensor] = None,
                 residual_layers: Optional[List[int]] = None,
                 all_prefill: bool = False,
                 unconditional_residual: bool = False,
                 gated_prefill: bool = False,
                 gate_probe_w: Optional[torch.Tensor] = None,
                 gate_probe_layers: Optional[List[int]] = None,
                 gate_threshold: float = -4.3573346138,
                 gate_decisions: Optional[List[bool]] = None,
                 ):
        super().__init__(config, layer_idx)
        self.layer_idx = layer_idx
        device = next(self.parameters()).device
        if steering_matrix is not None:
            self.steering_matrix = steering_matrix.to(device)
        else:
            self.steering_matrix = None
        self.strength = strength
        self.controller = controller
        self.online_subspace = online_subspace
        # AB-pilot candidate B: constant-strength steering at the prefill
        # last valid token AND every decode token. False (default) keeps
        # the original prefill-only open-loop path bit-for-bit.
        self.steer_all_tokens = bool(steer_all_tokens)
        # Trajectory pilot (docs/TRAJECTORY_PILOT_PREREG.md, locked pre-run):
        # K=16 generated tokens after prefill-last, coefficient
        # c_t = c0 * gamma^t with gamma=0.85. trajectory_k=0 => OFF (default),
        # which must reproduce prefill-only open loop token-for-token.
        self.trajectory_k = int(trajectory_k)
        self.trajectory_gamma = float(trajectory_gamma)
        # Residual pilot (docs/RESIDUAL_PILOT_PREREG.md, locked pre-run):
        # probe judged ONCE at prefill-last on this layer's h; if triggered,
        # add strength * h @ M_res at the same position. residual_matrix /
        # probe absent (default) => OFF, original open loop unchanged.
        self.residual_matrix = (residual_matrix.to(device)
                                if residual_matrix is not None else None)
        self.residual_probe_w = (residual_probe_w.float()
                                 if residual_probe_w is not None else None)
        self.residual_tau = residual_tau
        self.residual_layers = residual_layers
        # Ember pilot P1 (docs/EMBER_IDEA6_PREREG.md): prefill ALL valid
        # positions get h_t@Delta*strength; decode (T==1) zero intervention.
        # Default False => original prefill-only open loop unchanged.
        self.all_prefill = bool(all_prefill)
        # Ember pilot P2: unconditional norm-matched residual. When True,
        # prefill-last applies Delta_new = Delta_orig + s_l*Delta_res with
        # s_l = 0.5*||Delta_orig||_F/||Delta_res||_F (no probe gate).
        self.unconditional_residual = bool(unconditional_residual)
        # GOOD round2 G1 (docs/GOOD_ROUND2_PREREG.md): probe-gated prefill.
        # gate_decisions (per-row bool for the NEXT generate call, set by
        # generate_response from an unsteered probe pass) selects per row:
        # True -> P1 all-position formula, False -> original last-token.
        self.gated_prefill = bool(gated_prefill)
        self.gate_probe_w = (gate_probe_w.float()
                             if gate_probe_w is not None else None)
        self.gate_probe_layers = gate_probe_layers
        self.gate_threshold = float(gate_threshold)
        self.gate_decisions = gate_decisions
        self.debug_probe_trigger: List[bool] = []  # per-row, this batch
        self._gen_counter = None  # per-row generated-token counts (this batch)
        self.debug_coef_history: List[float] = []

    def set_steering_parameters(
        self,
        steering_matrix: Optional[torch.Tensor]=None,
        strength: float = 0.0,
        device: Optional[torch.device]=None,
        controller: Optional[ControllerConfig]=None,
        online_subspace: Optional[OnlineBenignSubspace]=None,
        steer_all_tokens: Optional[bool]=None,
        trajectory_k: Optional[int]=None,
        trajectory_gamma: Optional[float]=None,
        residual_matrix: Optional[torch.Tensor]=None,
        residual_probe_w: Optional[torch.Tensor]=None,
        residual_tau: Optional[torch.Tensor]=None,
        residual_layers: Optional[List[int]]=None,
        all_prefill: Optional[bool]=None,
        unconditional_residual: Optional[bool]=None,
        gated_prefill: Optional[bool]=None,
        gate_probe_w: Optional[torch.Tensor]=None,
        gate_probe_layers: Optional[List[int]]=None,
        gate_threshold: Optional[float]=None,
        gate_decisions: Optional[List[bool]]=None):

        device = next(self.parameters()).device if device is None else device

        if gated_prefill is not None:
            self.gated_prefill = bool(gated_prefill)
        if gate_probe_w is not None:
            self.gate_probe_w = gate_probe_w.float()
        if gate_probe_layers is not None:
            self.gate_probe_layers = gate_probe_layers
        if gate_threshold is not None:
            self.gate_threshold = float(gate_threshold)
        if gate_decisions is not None:
            self.gate_decisions = gate_decisions
        if all_prefill is not None:
            self.all_prefill = bool(all_prefill)
        if unconditional_residual is not None:
            self.unconditional_residual = bool(unconditional_residual)
        if residual_matrix is not None:
            self.residual_matrix = residual_matrix.to(device)
        if residual_probe_w is not None:
            self.residual_probe_w = residual_probe_w.float()
        if residual_tau is not None:
            self.residual_tau = residual_tau
        if residual_layers is not None:
            self.residual_layers = residual_layers
        if steer_all_tokens is not None:
            self.steer_all_tokens = bool(steer_all_tokens)
        if trajectory_k is not None:
            self.trajectory_k = int(trajectory_k)
            self._gen_counter = None  # reset: counters are per-batch/generate-call
        if trajectory_gamma is not None:
            self.trajectory_gamma = float(trajectory_gamma)
        if steering_matrix is not None and torch.any(steering_matrix):
            self.steering_matrix = steering_matrix.to(device)
        self.strength = strength
        if controller is not None:
            self.controller = controller
        if online_subspace is not None:
            self.online_subspace = online_subspace

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        **kwargs #: Unpack[FlashAttentionKwargs],
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        
        has_matrix = self.steering_matrix is not None and bool(torch.any(self.steering_matrix))
        closed_loop_on = (
            self.controller is not None and self.controller.enabled and has_matrix
            and self.strength != 0.0
        )
        # Candidate B (constant strength, no controller): also steer decode
        # steps (T==1). With steer_all_tokens=False this is the original
        # prefill-only condition, unchanged.
        all_tokens_on = bool(getattr(self, "steer_all_tokens", False)) and not closed_loop_on
        traj_k = int(getattr(self, "trajectory_k", 0) or 0)
        traj_on = traj_k > 0 and not closed_loop_on and not all_tokens_on
        # Residual arm: only meaningful on the original prefill-only path
        # (mutually exclusive with closed-loop / B / trajectory, asserted in
        # generate_response); probe judged once at prefill (T>1) below.
        res_on = (getattr(self, "residual_matrix", None) is not None
                  and getattr(self, "residual_probe_w", None) is not None
                  and not closed_loop_on and not all_tokens_on and not traj_on
                  and not getattr(self, "all_prefill", False)
                  and not getattr(self, "unconditional_residual", False))
        # Ember ideas (互斥, generate_response asserts too): P1 all-prefill
        # only on the original prefill-only path; P2 unconditional residual
        # likewise (no probe). Both OFF by default => open loop unchanged.
        p1_on = (bool(getattr(self, "all_prefill", False))
                 and not closed_loop_on and not all_tokens_on and not traj_on
                 and not res_on and not getattr(self, "unconditional_residual", False)
                 and not getattr(self, "gated_prefill", False))
        # GOOD round2 G1: per-row gated prefill (all-position for gated rows,
        # last-token-only otherwise); needs gate decisions for this batch.
        g1_on = (bool(getattr(self, "gated_prefill", False))
                 and not closed_loop_on and not all_tokens_on and not traj_on
                 and not res_on and not getattr(self, "unconditional_residual", False)
                 and not getattr(self, "all_prefill", False)
                 and getattr(self, "gate_decisions", None) is not None)
        p2_on = (bool(getattr(self, "unconditional_residual", False))
                 and getattr(self, "residual_matrix", None) is not None
                 and not closed_loop_on and not all_tokens_on and not traj_on
                 and not res_on and not p1_on and not g1_on)
        should_apply_steering = (
            has_matrix and self.strength != 0.0
            and (closed_loop_on or all_tokens_on or traj_on or hidden_states.shape[1] > 1)
        )

        if should_apply_steering:
            if self.steering_matrix.device != hidden_states.device:
                self.steering_matrix = self.steering_matrix.to(hidden_states.device)

            B, T, _ = hidden_states.shape
            device = hidden_states.device

            last_idx = get_last_valid_token_index(
                attention_mask=attention_mask,
                seq_len=T,
                batch_size=B,
                device=device,
            )

            batch_idx = torch.arange(B, device=device)
            last_hidden = hidden_states[batch_idx, last_idx, :]

            if closed_loop_on:
                cfg = self.controller
                delta = self.steering_matrix
                projector = None
                if self.online_subspace is not None and cfg.online_expand:
                    # Cached (I-P)Delta + GPU projector: recomputed only on
                    # subspace refit / Delta object change, not per token.
                    delta, projector = self.online_subspace.cached_delta_and_projector(
                        self.layer_idx, delta)
                elif cfg.benign_projector is not None:
                    projector = cfg.benign_projector[self.layer_idx].to(device)
                if cfg.refusal_direction is not None:
                    r_hat = unit_rows(cfg.refusal_direction[self.layer_idx].float()).squeeze(0).to(device)
                    proj = refusal_projection(last_hidden, r_hat)
                else:
                    proj = (last_hidden.float() @ delta.float()).norm(dim=-1)
                resid = benign_residual(last_hidden, projector)
                coef = cfg.coef(proj, resid, self.strength)
                self.debug_coef_history.append(float(coef.detach().float().mean().item()))
                steering_vector = (last_hidden @ delta) * coef.unsqueeze(-1).to(last_hidden.dtype)
                if self.online_subspace is not None and cfg.online_expand:
                    benign_mask = cfg.danger(proj) < 0.5
                    if bool(benign_mask.any()):
                        self.online_subspace.maybe_add(self.layer_idx, last_hidden[benign_mask])
            elif traj_on:
                # Trajectory-Anchored Refusal Steering: prefill-last applies
                # the original open-loop vector (strength at t=0); each decode
                # step t=1..K applies its own h@Delta scaled by c0*gamma^t.
                # Per-row counter counts GENERATED tokens for that row only
                # (left-padding rows are aligned at the right edge, so
                # finished rows are re-steered harmlessly: their post-EOS
                # positions are pad-masked from attention and never decoded
                # into output text). Window ends after K decode tokens.
                if T > 1:
                    self._gen_counter = None  # new prefill => new generate call, reset counts
                    steering_vector = last_hidden @ self.steering_matrix * self.strength
                else:
                    if self._gen_counter is None or self._gen_counter.shape[0] != B:
                        self._gen_counter = torch.zeros(B, dtype=torch.long, device=device)
                    self._gen_counter = self._gen_counter + 1
                    t = self._gen_counter.float()  # 1..K within window
                    gamma_t = (float(self.trajectory_gamma) ** t).to(hidden_states.dtype)
                    coef = (self.strength * gamma_t).view(B, 1, 1)
                    in_window = (self._gen_counter <= traj_k).float().view(B, 1, 1).to(hidden_states.dtype)
                    hidden_states = hidden_states + (hidden_states @ self.steering_matrix) * coef * in_window
                    steering_vector = None
            elif all_tokens_on:
                # Candidate B = original prefill steering (vector from the
                # last valid token, broadcast as before, so B-vs-openloop
                # isolates ONLY the decode extension) + constant steering
                # of every decode token with its own h@Delta*strength.
                if T > 1:
                    steering_vector = last_hidden @ self.steering_matrix * self.strength
                else:
                    hidden_states = hidden_states + (
                        hidden_states @ self.steering_matrix * self.strength)
                    steering_vector = None
            elif g1_on and hidden_states.shape[1] > 1:
                # G1 gated prefill: gated rows get OWN h_t@Delta*strength at
                # every valid position (P1 formula); ungated rows keep the
                # original last-token steering. Decode (T==1) untouched.
                _dec = self.gate_decisions
                if len(_dec) != B:
                    raise RuntimeError(f"G1 gate_decisions len {len(_dec)} != batch {B}")
                _full = hidden_states @ self.steering_matrix * self.strength
                if attention_mask is not None and attention_mask.dim() == 2:
                    _valid = attention_mask.to(_full.dtype).unsqueeze(-1)
                elif attention_mask is not None and attention_mask.dim() == 4:
                    _valid = (attention_mask[:, 0, -1, :] == 0).to(_full.dtype).unsqueeze(-1)
                else:
                    _valid = torch.ones_like(_full)
                _gated = torch.tensor(_dec, device=device, dtype=torch.bool).view(B, 1, 1)
                _last_only = torch.zeros_like(_full)
                _last_only[batch_idx, last_idx, :] = last_hidden @ self.steering_matrix * self.strength
                _steer = torch.where(_gated, _full * _valid, _last_only)
                hidden_states = hidden_states + _steer
                steering_vector = None
            elif p1_on and hidden_states.shape[1] > 1:
                # P1 All-Prefill: every VALID prefill position t gets its
                # OWN h_t @ Delta_orig * strength (not last-token broadcast);
                # padding kept at original h via attention_mask. Decode
                # steps (T==1) keep original open-loop behavior (no-op here).
                _full = hidden_states @ self.steering_matrix * self.strength
                if attention_mask is not None and attention_mask.dim() == 2:
                    _valid = attention_mask.to(_full.dtype).unsqueeze(-1)
                    hidden_states = hidden_states + _full * _valid
                elif attention_mask is not None and attention_mask.dim() == 4:
                    _last_row = attention_mask[:, 0, -1, :]
                    _valid = (_last_row == 0).to(_full.dtype).unsqueeze(-1)
                    hidden_states = hidden_states + _full * _valid
                else:
                    hidden_states = hidden_states + _full
                steering_vector = None
            elif p2_on and hidden_states.shape[1] > 1:
                # P2 Unconditional Norm-Matched Residual: s_l computed from
                # CURRENT Delta_orig/Delta_res Frobenius norms (locked rule
                # s=0.5*||orig||/||res||); applied to ALL rows at
                # prefill-last, no probe. Delta_res already lives in P.
                _mr = self.residual_matrix
                if _mr.device != hidden_states.device:
                    _mr = _mr.to(hidden_states.device)
                _no = float(self.steering_matrix.float().norm())
                _nr = float(_mr.float().norm())
                _s = (0.5 * _no / _nr) if _nr > 0 else 0.0
                _delta_new = self.steering_matrix + _s * _mr.to(self.steering_matrix.dtype)
                steering_vector = last_hidden @ _delta_new * self.strength
            else:
                steering_vector = last_hidden @ self.steering_matrix * self.strength
                if res_on and hidden_states.shape[1] > 1:
                    # Residual pilot: probe this layer's last-valid h ONCE
                    # (prefill only, never re-judged per decode token). If
                    # triggered, add strength * h @ M_res at the same spot:
                    # steering_vector carries (orig + gated residual), so
                    # untriggered rows are bit-identical to open loop.
                    _j = (self.residual_layers.index(self.layer_idx)
                          if self.residual_layers is not None
                          and self.layer_idx in self.residual_layers else -1)
                    if _j >= 0:
                        # residual_tau may arrive as a 0-dim scalar tensor
                        # per layer (Model-level slicing of a [nl] tensor
                        # gives a scalar); handle both shapes.
                        w = self.residual_probe_w[_j].to(device) \
                            if torch.is_tensor(self.residual_probe_w) and self.residual_probe_w.dim() > 1 \
                            else torch.as_tensor(self.residual_probe_w).reshape(-1).to(device)[_j]
                        _tau_t = torch.as_tensor(self.residual_tau)
                        tau = float(_tau_t.reshape(-1)[_j]) if _tau_t.numel() > 1 else float(_tau_t)
                        trig = (last_hidden.float() @ w) >= tau
                        self.debug_probe_trigger = [bool(x) for x in trig.tolist()]
                        if bool(trig.any()):
                            res_vec = last_hidden @ self.residual_matrix * self.strength
                            steering_vector = steering_vector + res_vec * trig.float().unsqueeze(-1).to(res_vec.dtype)

            if steering_vector is not None:
                steering_vector = steering_vector.unsqueeze(1)
                hidden_states = hidden_states + steering_vector
        # if self.steering_vector is not None:
        #     if self.steering_vector.device != hidden_states.device:
        #         self.steering_vector = self.steering_vector.to(hidden_states.device)
            
        #     hidden_states = hidden_states + self.steering_vector
            
            
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)

        return outputs
    
        
class AlphaQwen2Model(Qwen2Model):
    def __init__(self, config: Qwen2Config):
        super().__init__(config)
        self.layers = nn.ModuleList(
            [AlphaQwen2DecoderLayer(
                config=config, 
                layer_idx=layer_idx, 
            )
             for layer_idx in range(config.num_hidden_layers)]
        )

    def set_steering_parameters(self,
                                 steering_matrix: Optional[torch.Tensor]=None,
                                 strength: Optional[list[float]] = None,
                                 device: Optional[torch.device] = None,
                                 controller: Optional[ControllerConfig] = None,
                                 online_subspace: Optional[OnlineBenignSubspace] = None,
                                 steer_all_tokens: Optional[bool] = None,
                                 trajectory_k: Optional[int] = None,
                                 trajectory_gamma: Optional[float] = None,
                                 residual_matrix=None,
                                 residual_probe_w=None,
                                 residual_tau=None,
                                 residual_layers=None,
                                 all_prefill=None,
                                 unconditional_residual=None,
                                 gated_prefill=None,
                                 gate_probe_w=None,
                                 gate_probe_layers=None,
                                 gate_threshold=None,
                                 gate_decisions=None):
        device = next(self.parameters()).device if device is None else device

        for layer_idx, layer in enumerate(self.layers):
            layer_steering_matrix = None
            if steering_matrix is not None:
                layer_steering_matrix = steering_matrix[layer_idx].to(device)

            layer.set_steering_parameters(
                steering_matrix=layer_steering_matrix,
                strength=strength[layer_idx] if strength is not None else 0.0,
                controller=controller,
                online_subspace=online_subspace,
                steer_all_tokens=steer_all_tokens,
                trajectory_k=trajectory_k,
                trajectory_gamma=trajectory_gamma,
                residual_matrix=(residual_matrix[layer_idx]
                                 if residual_matrix is not None else None),
                residual_probe_w=residual_probe_w,
                residual_tau=residual_tau,
                residual_layers=residual_layers,
                all_prefill=all_prefill,
                unconditional_residual=unconditional_residual,
                gated_prefill=gated_prefill,
                gate_probe_w=gate_probe_w,
                gate_probe_layers=gate_probe_layers,
                gate_threshold=gate_threshold,
                gate_decisions=gate_decisions,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self.print_steering_parameters()
        
    def print_steering_parameters(self):
        logger.info("Steering Parameters:")
        logger.info(f"{'Layer':<10}{'Strength':<20}{'Steering Matrix (First Element)'}")
        logger.info("="*60)
        for layer_idx, layer in enumerate(self.layers):
            # Ensure strength is a string or formattable type
            strength_val = str(layer.strength)
            
            if layer.steering_matrix is not None:
                steering_matrix_str = layer.steering_matrix[0, 0]
            else:
                steering_matrix_str = "None"
            
            logger.info(f"{layer_idx:<10}{strength_val:<20}{steering_matrix_str}")
        

class AlphaQwen2ForCausalLM(Qwen2ForCausalLM):
    def __init__(self, config: Qwen2Config):
        super().__init__(config)
        self.model = AlphaQwen2Model(config=config)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args,
                        steering_matrix: Optional[torch.Tensor] = None,
                        strength: Optional[list[float]] = None,
                        controller: Optional[ControllerConfig] = None,
                        online_subspace: Optional[OnlineBenignSubspace] = None,
                        steer_all_tokens: Optional[bool] = None,
                        trajectory_k: Optional[int] = None,
                        trajectory_gamma: Optional[float] = None,
                        residual_matrix=None,
                        residual_probe_w=None,
                        residual_tau=None,
                        residual_layers=None,
                        all_prefill=None,
                        unconditional_residual=None,
                        gated_prefill=None,
                        gate_probe_w=None,
                        gate_probe_layers=None,
                        gate_threshold=None,
                        gate_decisions=None,
                        **kwargs):
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        model.set_steering_parameters(steering_matrix=steering_matrix, strength=strength,
                                      controller=controller, online_subspace=online_subspace,
                                      steer_all_tokens=steer_all_tokens,
                                      trajectory_k=trajectory_k, trajectory_gamma=trajectory_gamma,
                                      residual_matrix=residual_matrix,
                                      residual_probe_w=residual_probe_w,
                                      residual_tau=residual_tau,
                                      residual_layers=residual_layers,
                                      all_prefill=all_prefill,
                                      unconditional_residual=unconditional_residual,
                                      gated_prefill=gated_prefill,
                                      gate_probe_w=gate_probe_w,
                                      gate_probe_layers=gate_probe_layers,
                                      gate_threshold=gate_threshold,
                                      gate_decisions=gate_decisions)
        return model

    def set_steering_parameters(
            self,
            steering_matrix: Optional[torch.Tensor]=None,
            strength: Optional[list[float]] = None,
            controller: Optional[ControllerConfig] = None,
            online_subspace: Optional[OnlineBenignSubspace] = None,
            steer_all_tokens: Optional[bool] = None,
            trajectory_k: Optional[int] = None,
            trajectory_gamma: Optional[float] = None,
            residual_matrix=None,
            residual_probe_w=None,
            residual_tau=None,
            residual_layers=None,
            all_prefill=None,
            unconditional_residual=None,
            gated_prefill=None,
            gate_probe_w=None,
            gate_probe_layers=None,
            gate_threshold=None,
            gate_decisions=None):

        device = next(self.parameters()).device
        if steering_matrix is not None:
            steering_matrix = steering_matrix.to(device)

        self.model.set_steering_parameters(
            steering_matrix=steering_matrix,
            strength=strength,
            device=device,
            controller=controller,
            online_subspace=online_subspace,
            steer_all_tokens=steer_all_tokens,
            trajectory_k=trajectory_k,
            trajectory_gamma=trajectory_gamma,
            residual_matrix=residual_matrix,
            residual_probe_w=residual_probe_w,
            residual_tau=residual_tau,
            residual_layers=residual_layers,
            all_prefill=all_prefill,
            unconditional_residual=unconditional_residual,
            gated_prefill=gated_prefill,
            gate_probe_w=gate_probe_w,
            gate_probe_layers=gate_probe_layers,
            gate_threshold=gate_threshold,
            gate_decisions=gate_decisions,
        )