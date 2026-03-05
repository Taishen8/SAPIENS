import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from models.backbones.transformers import ChemphyEmbedding, RelevanceStopper
from models.backbones.lstm import BahdanauAttention


class pepGRU(nn.Module):
    """GRU backbone for peptide sequences supporting vanilla, bidirectional, and bidirectional+attention variants."""

    def __init__(
        self,
        input_dim=20,
        hidden_dim=32,
        seq_len=30,
        variant="vanilla",  # "vanilla", "bidirectional", "bidirectional_attention"
        num_layers=2,
        dropout=0.2,
        attention_dim=None,  # Dimension for Bahdanau attention
        position_embd=True,
        pos_embd_n=10000,
        feature_file=None,
        # Legacy parameters (kept for compatibility)
        use_noise=False,
        use_chemphy=False,
        embd_type="chemphy",
    ):
        super(pepGRU, self).__init__()

        if feature_file is None:
            raise ValueError("feature_file must be provided for ChemphyEmbedding")

        if variant not in ["vanilla", "bidirectional", "bidirectional_attention"]:
            raise ValueError(
                f"variant must be 'vanilla', 'bidirectional', or 'bidirectional_attention', got {variant}"
            )

        self.embedding = ChemphyEmbedding(
            input_dim,
            hidden_dim,
            seq_len=seq_len,
            position_embd=position_embd,
            pos_embd_n=pos_embd_n,
            feature_file=feature_file,
        )

        self.variant = variant
        self.hidden_dim = hidden_dim
        self.seq_len = seq_len
        self.d_out = hidden_dim
        self.num_layers = num_layers
        self.relevance_stopper = RelevanceStopper()

        # Determine if bidirectional
        bidirectional = variant in ["bidirectional", "bidirectional_attention"]

        # GRU layer
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
        )

        # For bidirectional, output dimension is doubled
        gru_output_dim = hidden_dim * 2 if bidirectional else hidden_dim

        # Projection layer to match hidden_dim if needed
        if gru_output_dim != hidden_dim:
            self.projection = nn.Linear(gru_output_dim, hidden_dim)
        else:
            self.projection = None

        # Bahdanau attention for bidirectional_attention variant
        if variant == "bidirectional_attention":
            self.attention = BahdanauAttention(
                hidden_dim=gru_output_dim, attention_dim=attention_dim
            )
            # Project attention context to hidden_dim
            if gru_output_dim != hidden_dim:
                self.attention_proj = nn.Linear(gru_output_dim, hidden_dim)
            else:
                self.attention_proj = None
        else:
            self.attention = None
            self.attention_proj = None

        self.dropout = nn.Dropout(dropout)

    def forward(self, seq, mask):
        """Forward pass through GRU backbone.

        Args:
            seq: Integer token sequence [batch_size, seq_len]
            mask: Padding mask [batch_size, seq_len] (1 for padding, 0 for valid tokens)

        Returns:
            Output tensor [batch_size, seq_len, hidden_dim]
        """
        # Embedding
        seq_embd = self.embedding(seq)  # [batch_size, seq_len, hidden_dim]

        # Apply mask to embeddings (set padding to zero)
        if mask is not None:
            # mask: 1 for padding, 0 for valid -> invert for masking
            valid_mask = (~mask.bool()).unsqueeze(-1)  # [batch_size, seq_len, 1]
            seq_embd = seq_embd * valid_mask

        # GRU forward pass
        gru_out, hidden = self.gru(seq_embd)  # gru_out: [batch_size, seq_len, gru_output_dim]

        # Apply mask to GRU output
        if mask is not None:
            valid_mask = (~mask.bool()).unsqueeze(-1)
            gru_out = gru_out * valid_mask

        if self.variant == "vanilla":
            # Return all hidden states
            output = gru_out

        elif self.variant == "bidirectional":
            # Return all hidden states (already concatenated forward/backward)
            output = gru_out

        else:  # variant == "bidirectional_attention"
            # Apply Bahdanau attention to get single context vector
            context_vector, attention_weights = self.attention(gru_out, mask)

            # Project if needed
            if self.attention_proj is not None:
                context_vector = self.attention_proj(context_vector)

            # Broadcast context vector to all time steps
            # [batch_size, hidden_dim] -> [batch_size, seq_len, hidden_dim]
            output = context_vector.unsqueeze(1).expand(-1, self.seq_len, -1)

        # Final projection if needed (for bidirectional without attention)
        if self.projection is not None and self.variant != "bidirectional_attention":
            output = self.projection(output)

        # Apply dropout
        output = self.dropout(output)

        return output

    def forward_from_chemphy(self, seq, chemphy, mask):
        """Forward pass using pre-computed chemphy features."""
        mask = self.relevance_stopper(mask)
        seq = self.relevance_stopper(seq)
        seq_embd = self.embedding.forward_from_chemphy(seq, chemphy)

        if mask is not None:
            valid_mask = (~mask.bool()).unsqueeze(-1)
            seq_embd = seq_embd * valid_mask

        gru_out, hidden = self.gru(seq_embd)

        if mask is not None:
            valid_mask = (~mask.bool()).unsqueeze(-1)
            gru_out = gru_out * valid_mask

        if self.variant == "vanilla":
            output = gru_out
        elif self.variant == "bidirectional":
            output = gru_out
        else:  # variant == "bidirectional_attention"
            context_vector, attention_weights = self.attention(gru_out, mask)
            if self.attention_proj is not None:
                context_vector = self.attention_proj(context_vector)
            output = context_vector.unsqueeze(1).expand(-1, self.seq_len, -1)

        if self.projection is not None and self.variant != "bidirectional_attention":
            output = self.projection(output)

        output = self.dropout(output)

        return output
