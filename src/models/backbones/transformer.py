# mypy: allow-untyped-defs
import copy
from typing import Callable, Optional, Union, Tuple

import torch
import math
import operator
import torch.nn.functional as F
from torch import Tensor
from torch.nn.init import xavier_uniform_

from torch.nn.modules.container import ModuleList
from torch.nn.modules.dropout import Dropout
from torch.nn.modules.linear import Linear, NonDynamicallyQuantizableLinear
from torch.nn import Parameter
from torch.nn.modules.module import Module
from torch.nn.modules.normalization import LayerNorm
from torch.nn.modules.activation import ReLU, GELU
#from torch.nn import MultiheadAttention


__all__ = [
    "Transformer",
    "TransformerEncoder",
    "TransformerDecoder",
    "TransformerEncoderLayer",
    "TransformerDecoderLayer",
]

class Identity(Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        return x

class MultiheadAttention(Module):
    """Simplified MultiheadAttention with custom implementation supporting only key_padding_mask.
    
    NOTE: Uses separate nn.Linear modules for Q/K/V projections instead of F.linear
    to enable proper LRP rule application via lxt Composite registration.
    """

    def __init__(
        self,
        embed_dim,
        num_heads,
        dropout=0.0,
        bias=True,
        batch_first=False,
        device=None,
        dtype=None,
    ) -> None:
        if embed_dim <= 0 or num_heads <= 0:
            raise ValueError(
                f"embed_dim and num_heads must be greater than 0,"
                f" got embed_dim={embed_dim} and num_heads={num_heads} instead"
            )
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.batch_first = batch_first
        self.head_dim = embed_dim // num_heads
        assert (
            self.head_dim * num_heads == self.embed_dim
        ), "embed_dim must be divisible by num_heads"

        # Use separate Linear modules for Q, K, V projections (LRP-compatible)
        self.q_proj = Linear(embed_dim, embed_dim, bias=bias, **factory_kwargs)
        self.k_proj = Linear(embed_dim, embed_dim, bias=bias, **factory_kwargs)
        self.v_proj = Linear(embed_dim, embed_dim, bias=bias, **factory_kwargs)
        
        # Keep in_proj_weight/bias as a view for backward compatibility with saved models
        # These will be populated by _sync_proj_weights after loading
        self._has_legacy_weights = False
        
        self.out_proj = NonDynamicallyQuantizableLinear(
            embed_dim, embed_dim, bias=bias, **factory_kwargs
        )
        self.dropout_layer = Dropout(dropout)

        self._reset_parameters()

        self.debug1 = Identity()
        self.debug2 = Identity()
        self.debug3 = Identity()


    def _reset_parameters(self) -> None:
        xavier_uniform_(self.q_proj.weight)
        xavier_uniform_(self.k_proj.weight)
        xavier_uniform_(self.v_proj.weight)
        if self.q_proj.bias is not None:
            self.q_proj.bias.data.zero_()
            self.k_proj.bias.data.zero_()
            self.v_proj.bias.data.zero_()
            self.out_proj.bias.data.zero_()
    
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        """Handle loading from old state_dict format with in_proj_weight/in_proj_bias."""
        # Check if we're loading from old format (with in_proj_weight)
        in_proj_weight_key = prefix + 'in_proj_weight'
        in_proj_bias_key = prefix + 'in_proj_bias'
        
        if in_proj_weight_key in state_dict:
            # Split the combined weight into Q, K, V
            in_proj_weight = state_dict.pop(in_proj_weight_key)
            w_q, w_k, w_v = in_proj_weight.chunk(3, dim=0)
            state_dict[prefix + 'q_proj.weight'] = w_q
            state_dict[prefix + 'k_proj.weight'] = w_k
            state_dict[prefix + 'v_proj.weight'] = w_v
            
        if in_proj_bias_key in state_dict:
            in_proj_bias = state_dict.pop(in_proj_bias_key)
            b_q, b_k, b_v = in_proj_bias.chunk(3, dim=0)
            state_dict[prefix + 'q_proj.bias'] = b_q
            state_dict[prefix + 'k_proj.bias'] = b_k
            state_dict[prefix + 'v_proj.bias'] = b_v
        
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Compute attention outputs using query, key, and value embeddings."""
        """
        # Convert to (seq_len, batch, embed_dim) format for F.multi_head_attention_forward
        is_batched = query.dim() == 3
        if self.batch_first and is_batched:
            query, key, value = (x.transpose(1, 0) for x in (query, key, value))

        attn_output, attn_output_weights = F.multi_head_attention_forward(
            query,
            key,
            value,
            self.embed_dim,
            self.num_heads,
            self.in_proj_weight,
            self.in_proj_bias,
            None,  # bias_k
            None,  # bias_v
            False,  # add_zero_attn
            self.dropout,
            self.out_proj.weight,
            self.out_proj.bias,
            training=self.training,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=None,
            average_attn_weights=True,
            is_causal=False,
        )

        if self.batch_first and is_batched:
            return attn_output.transpose(1, 0), attn_output_weights
        else:
            return attn_output, attn_output_weights
        #"""
        # Handle unbatched input
        is_batched = True

        # Convert to (seq_len, batch, embed_dim) format for internal computation
        query, key, value = (x.transpose(1, 0) for x in (query, key, value))
        # key_padding_mask stays as [batch_size, seq_len] - no need to transpose

        seq_len, batch_size, embed_dim = query.shape
        
        # Use nn.Linear modules for Q, K, V projections (LRP-compatible)
        # Reshape for batch processing: (seq_len, batch, embed) -> (seq_len * batch, embed)
        query_flat = query.reshape(-1, embed_dim)
        key_flat = key.reshape(-1, embed_dim)
        value_flat = value.reshape(-1, embed_dim)
        
        q = self.q_proj(query_flat).reshape(seq_len, batch_size, embed_dim)
        k = self.k_proj(key_flat).reshape(seq_len, batch_size, embed_dim)
        v = self.v_proj(value_flat).reshape(seq_len, batch_size, embed_dim)

        q = q.view(seq_len, batch_size * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.view(seq_len, batch_size * self.num_heads, self.head_dim).transpose(0, 1)
        v = v.view(seq_len, batch_size * self.num_heads, self.head_dim).transpose(0, 1)

        # It's right until here

        # Apply key_padding_mask if provided
        if key_padding_mask is not None:
            key_padding_mask = (
                key_padding_mask.view(batch_size, 1, 1, seq_len)
                .expand(-1, self.num_heads, -1, -1)
                .reshape(batch_size * self.num_heads, 1, seq_len)
            )
            attn_mask = key_padding_mask
            # Removed conditional check for FX tracing compatibility
            # Always reshape to [batch_size, num_heads, -1, seq_len]
            # This works for normal cases (batch_size * num_heads > 1)
            # For edge case (batch_size=1, num_heads=1), the reshape still works correctly
            attn_mask = attn_mask.view(batch_size, self.num_heads, -1, seq_len)

        q = q.view(batch_size, self.num_heads, seq_len, self.head_dim)
        k = k.view(batch_size, self.num_heads, seq_len, self.head_dim)
        v = v.view(batch_size, self.num_heads, seq_len, self.head_dim)

        dropout_p = self.dropout if self.training else 0.0

        L, S = q.size(-2), k.size(-2)
        scale_factor = 1 / math.sqrt(q.size(-1))
        attn_bias = torch.zeros_like(attn_mask)
        attn_bias.masked_fill_(attn_mask.bool().logical_not(), float("-inf"))

        attn_weight = torch.matmul(q, k.transpose(-2, -1) * scale_factor)
        attn_weight = attn_weight + attn_bias
        attn_weight = torch.nn.functional.softmax(attn_weight, dim=-1)
        attn_weight = self.dropout_layer(attn_weight)

        v = self.debug1(v)
        attn_weight = self.debug2(attn_weight)

        attn_output = torch.matmul(attn_weight, v)

        attn_output = (
            attn_output.permute(2, 0, 1, 3)
            .contiguous()
            .view(batch_size * seq_len, embed_dim)
        )
        attn_output = self.out_proj(attn_output)
        attn_output = attn_output.view(seq_len, batch_size, attn_output.size(1))
        if self.batch_first:
            attn_output = attn_output.transpose(0, 1)

        attn_output = self.debug3(attn_output)

        return attn_output, None


class Transformer(Module):
    """A basic transformer layer."""

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: Union[str, Callable[[Tensor], Tensor]] = F.relu,
        layer_norm_eps: float = 1e-5,
        batch_first: bool = True,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        torch._C._log_api_usage_once(f"torch.nn.modules.{self.__class__.__name__}")

        encoder_layer = TransformerEncoderLayer(
            d_model,
            nhead,
            dim_feedforward,
            dropout,
            activation,
            layer_norm_eps,
            batch_first,
            bias,
            **factory_kwargs,
        )
        encoder_norm = LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.encoder = TransformerEncoder(
            encoder_layer, num_encoder_layers, encoder_norm
        )

        decoder_layer = TransformerDecoderLayer(
            d_model,
            nhead,
            dim_feedforward,
            dropout,
            activation,
            layer_norm_eps,
            batch_first,
            bias,
            **factory_kwargs,
        )
        decoder_norm = LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.decoder = TransformerDecoder(
            decoder_layer, num_decoder_layers, decoder_norm
        )

        self._reset_parameters()

        self.d_model = d_model
        self.nhead = nhead
        self.batch_first = batch_first

    def forward(
        self,
        src: Tensor,
        tgt: Tensor,
        src_key_padding_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Take in and process masked source/target sequences."""
        memory = self.encoder(src, src_key_padding_mask=src_key_padding_mask)
        output = self.decoder(
            tgt,
            memory,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return output

    def _reset_parameters(self) -> None:
        """Initiate parameters in the transformer model."""
        for p in self.parameters():
            if p.dim() > 1:
                xavier_uniform_(p)


class TransformerEncoder(Module):
    """TransformerEncoder is a stack of N encoder layers."""

    __constants__ = ["norm"]

    def __init__(
        self,
        encoder_layer: "TransformerEncoderLayer",
        num_layers: int,
        norm: Optional[Module] = None,
    ) -> None:
        super().__init__()
        torch._C._log_api_usage_once(f"torch.nn.modules.{self.__class__.__name__}")
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(
        self,
        src: Tensor,
        src_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Pass the input through the encoder layers in turn."""
        output = src

        for mod in self.layers:
            output = mod(output, src_key_padding_mask=src_key_padding_mask)

        if self.norm is not None:
            output = self.norm(output)

        return output


class TransformerDecoder(Module):
    """TransformerDecoder is a stack of N decoder layers."""

    __constants__ = ["norm"]

    def __init__(
        self,
        decoder_layer: "TransformerDecoderLayer",
        num_layers: int,
        norm: Optional[Module] = None,
    ) -> None:
        super().__init__()
        torch._C._log_api_usage_once(f"torch.nn.modules.{self.__class__.__name__}")
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Pass the inputs (and mask) through the decoder layer in turn."""
        output = tgt

        for mod in self.layers:
            output = mod(
                output,
                memory,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )

        if self.norm is not None:
            output = self.norm(output)

        return output


class TransformerEncoderLayer(Module):
    """TransformerEncoderLayer is made up of self-attn and feedforward network."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: Union[str, Callable[[Tensor], Tensor]] = F.relu,
        layer_norm_eps: float = 1e-5,
        batch_first: bool = False,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.self_attn = MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            bias=bias,
            batch_first=batch_first,
            **factory_kwargs,
        )
        # Implementation of Feedforward model
        self.linear1 = Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)

        self.norm1 = LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.norm2 = LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)

        # Legacy string support for activation function.
        if isinstance(activation, str):
            activation = _get_activation_fn(activation)

        self.activation = activation

    def forward(
        self,
        src: Tensor,
        src_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Pass the input through the encoder layer."""
        x = src
        x = self.norm1(x + self._sa_block(x, src_key_padding_mask))
        x = self.norm2(x + self._ff_block(x))

        return x

    # self-attention block
    def _sa_block(
        self,
        x: Tensor,
        key_padding_mask: Optional[Tensor],
    ) -> Tensor:
        x = self.self_attn(
            x,
            x,
            x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]
        return self.dropout1(x)

    # feed forward block
    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)


class TransformerDecoderLayer(Module):
    """TransformerDecoderLayer is made up of self-attn, multi-head-attn and feedforward network."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: Union[str, Callable[[Tensor], Tensor]] = F.relu,
        layer_norm_eps: float = 1e-5,
        batch_first: bool = False,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.self_attn = MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=batch_first,
            bias=bias,
            **factory_kwargs,
        )
        self.multihead_attn = MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=batch_first,
            bias=bias,
            **factory_kwargs,
        )
        # Implementation of Feedforward model
        self.linear1 = Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)

        self.norm1 = LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.norm2 = LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.norm3 = LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.dropout3 = Dropout(dropout)
        
        # Legacy string support for activation function.
        if isinstance(activation, str):
            self.activation = _get_activation_fn(activation)
        else:
            self.activation = activation

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Pass the inputs (and mask) through the decoder layer."""
        x = tgt
        x = self.norm1(x + self._sa_block(x, tgt_key_padding_mask))
        x = self.norm2(x + self._mha_block(x, memory, memory_key_padding_mask))
        x = self.norm3(x + self._ff_block(x))
        return x

    # self-attention block
    def _sa_block(
        self,
        x: Tensor,
        key_padding_mask: Optional[Tensor],
    ) -> Tensor:
        x = self.self_attn(
            x,
            x,
            x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]
        return self.dropout1(x)

    # multihead attention block
    def _mha_block(
        self,
        x: Tensor,
        mem: Tensor,
        key_padding_mask: Optional[Tensor],
    ) -> Tensor:
        x = self.multihead_attn(
            x,
            mem,
            mem,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]
        return self.dropout2(x)

    # feed forward block
    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout3(x)


def _get_clones(module, N):
    """Create N copies of a module."""
    return ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation: str) -> Callable[[Tensor], Tensor]:
    """Get activation function by name."""
    if activation == "relu":
        return ReLU()
    elif activation == "gelu":
        return GELU()

    raise RuntimeError(f"activation should be relu/gelu, not {activation}")
