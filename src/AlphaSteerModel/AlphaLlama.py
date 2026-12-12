import os
import logging
import datetime

import torch.nn as nn
import torch
from transformers import LlamaForCausalLM, LlamaModel, LlamaConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

# Add these imports
from typing import Optional, Tuple, Union, List, Dict #, Unpack
from transformers.cache_utils import Cache
# from transformers.models.llama.modeling_llama import FlashAttentionKwargs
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
    'AlphaLlamaForCausalLM',
    ]


class AlphaLlamaDecoderLayer(LlamaDecoderLayer):
    def __init__(self, config: LlamaConfig,
                 layer_idx: int,
                 steering_matrix: Optional[torch.Tensor] = None,
                 strength: float = 0.0,
                 controller: Optional[ControllerConfig] = None,
                 online_subspace: Optional[OnlineBenignSubspace] = None,
                 ):
        super().__init__(config, layer_idx)
        self.layer_idx = layer_idx
        device = next(self.parameters()).device
        if steering_matrix is not None:
            self.steering_matrix = steering_matrix.to(device)
        else:
            self.steering_matrix = None
        self.strength = strength
        # Closed-loop controller (None / disabled => original open-loop path).
        self.controller = controller
        self.online_subspace = online_subspace
        # Diagnostics for self-tests: per-step coef history (batch=1 friendly).
        self.debug_coef_history: List[float] = []

    def set_steering_parameters(self,
        steering_matrix: Optional[torch.Tensor]=None,
        strength: float = 0.0,
        device: Optional[torch.device]=None,
        controller: Optional[ControllerConfig]=None,
        online_subspace: Optional[OnlineBenignSubspace]=None):

        device = next(self.parameters()).device if device is None else device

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
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        # **kwargs: Unpack[FlashAttentionKwargs],
        **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        """
        Use attention_mask to find the last non-PAD token for each sample,
        then compute the steering_vector based on the hidden state at that position.
        This approach is robust to both left and right padding.
        """
        # Steering gate.
        # - Open-loop (default, controller disabled): original behaviour exactly —
        #   prefill only (T > 1), fixed strength, last valid token, broadcast.
        # - Closed-loop (controller.enabled): every step (prefill + every decode
        #   token) re-measures refusal projection + benign residual at the current
        #   position and applies coef(h) * (h @ Delta). Benign samples feed the
        #   online subspace buffer (low-frequency refit, see closed_loop.py).
        has_matrix = self.steering_matrix is not None and bool(torch.any(self.steering_matrix))
        closed_loop_on = (
            self.controller is not None and self.controller.enabled and has_matrix
            and self.strength != 0.0
        )
        should_apply_steering = (
            has_matrix and self.strength != 0.0
            and (closed_loop_on or hidden_states.shape[1] > 1)
        )

        if should_apply_steering:
            if self.steering_matrix.device != hidden_states.device:
                self.steering_matrix = self.steering_matrix.to(hidden_states.device)

            B, T, D = hidden_states.shape
            device = hidden_states.device

            last_idx = get_last_valid_token_index(
                attention_mask=attention_mask,
                seq_len=T,
                batch_size=B,
                device=device,
            )  # (B,)
            batch_idx = torch.arange(B, device=device)
            last_hidden = hidden_states[batch_idx, last_idx, :]  # (B, D)

            if closed_loop_on:
                cfg = self.controller
                # Effective Delta: online-expanded subspace reprojects Delta out of
                # newly-protected benign directions (low-frequency, cached per fit).
                delta = self.steering_matrix
                projector = None
                if self.online_subspace is not None and cfg.online_expand:
                    # Cached (I-P)Delta + GPU projector: recomputed only on
                    # subspace refit / Delta object change, not per token.
                    delta, projector = self.online_subspace.cached_delta_and_projector(
                        self.layer_idx, delta)
                elif cfg.benign_projector is not None:
                    projector = cfg.benign_projector[self.layer_idx].to(device)

                r_hat = None
                if cfg.refusal_direction is not None:
                    r_hat = unit_rows(cfg.refusal_direction[self.layer_idx].float()).squeeze(0).to(device)
                if r_hat is not None:
                    proj = refusal_projection(last_hidden, r_hat)  # (B,)
                else:
                    # Fallback sensor: norm of the open-loop steering output.
                    proj = (last_hidden.float() @ delta.float()).norm(dim=-1)
                resid = benign_residual(last_hidden, projector)
                coef = cfg.coef(proj, resid, self.strength)  # (B,)
                self.debug_coef_history.append(float(coef.detach().float().mean().item()))
                steering_vector = (last_hidden @ delta) * coef.unsqueeze(-1).to(last_hidden.dtype)
                # Online expansion: benign steps (danger low) enter the buffer.
                if self.online_subspace is not None and cfg.online_expand:
                    danger = cfg.danger(proj)
                    benign_mask = danger < 0.5
                    if bool(benign_mask.any()):
                        self.online_subspace.maybe_add(
                            self.layer_idx, last_hidden[benign_mask])
            else:
                # ---- original open-loop path (unchanged numerics) ----
                steering_vector = last_hidden @ self.steering_matrix * self.strength

            steering_vector = steering_vector.unsqueeze(1)
            hidden_states = hidden_states + steering_vector
            
        residual = hidden_states # resid_pre - save for residual connection

        hidden_states = self.input_layernorm(hidden_states)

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
        residual = hidden_states # resid_mid - save after attention residual
        
        # Normalize hidden states after attention, then pass through MLP
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        
        # resid_post - final residual connection
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)

        return outputs


    def fnn_output(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> torch.FloatTensor:
        """
        Forward pass through the layer, but stop at the MLP output (before residual connection).
        """
        residual = hidden_states # resid pre
        
        hidden_states = self.input_layernorm(hidden_states)
        
        hidden_states, _ = self.self_attn(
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
        residual = hidden_states  # Update residual
        
        hidden_states = self.post_attention_layernorm(hidden_states)
        
        mlp_output = self.mlp(hidden_states)

        return mlp_output

class AlphaLlamaModel(LlamaModel):
    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        # Replace the layers with our custom Alpha layers, keeping everything else unchanged
        self.layers = nn.ModuleList(
            [AlphaLlamaDecoderLayer(
                config=config, 
                layer_idx=layer_idx,
            )
             for layer_idx in range(config.num_hidden_layers)]
        )

    def set_steering_parameters(
        self,
        steering_matrix: Optional[torch.Tensor]=None,
        strength: Optional[list[float]] = None,
        device: Optional[torch.device] = None,
        controller: Optional[ControllerConfig] = None,
        online_subspace: Optional[OnlineBenignSubspace] = None):
        device = next(self.parameters()).device if device is None else device

        if steering_matrix is not None:
            steering_matrix = steering_matrix.to(device)

        for layer_idx, layer in enumerate(self.layers):
            layer_steering_matrix = None
            if steering_matrix is not None:
                layer_steering_matrix = steering_matrix[layer_idx]

            layer.set_steering_parameters(
                steering_matrix=layer_steering_matrix,
                strength=strength[layer_idx] if strength is not None else 0.0,
                controller=controller,
                online_subspace=online_subspace,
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
    


class AlphaLlamaForCausalLM(LlamaForCausalLM):
    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        self.model = AlphaLlamaModel(config=config)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args,
                        steering_matrix: Optional[torch.Tensor] = None,
                        strength: Optional[list[float]] = None,
                        controller: Optional[ControllerConfig] = None,
                        online_subspace: Optional[OnlineBenignSubspace] = None,
                        **kwargs):
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        model.set_steering_parameters(steering_matrix=steering_matrix, strength=strength,
                                      controller=controller, online_subspace=online_subspace)
        return model

    def set_steering_parameters(
            self,
            steering_matrix: Optional[torch.Tensor]=None,
            strength: Optional[list[float]] = None,
            controller: Optional[ControllerConfig] = None,
            online_subspace: Optional[OnlineBenignSubspace] = None):

        device = next(self.parameters()).device
        if steering_matrix is not None:
            steering_matrix = steering_matrix.to(device)
        self.model.set_steering_parameters(
            steering_matrix=steering_matrix,
            strength=strength,
            device=device,
            controller=controller,
            online_subspace=online_subspace,
        )
        