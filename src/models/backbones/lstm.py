import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from models.backbones.transformers import ChemphyEmbedding, RelevanceStopper


class BahdanauAttention(nn.Module):
    """Bahdanau attention mechanism for LSTM/GRU."""

    def __init__(self, hidden_dim, attention_dim=None):
        super(BahdanauAttention, self).__init__()
        self.hidden_dim = hidden_dim
        self.attention_dim = attention_dim or hidden_dim

        # Alignment model: v^T * tanh(W1 * h_t + W2 * h_s)
        self.W1 = nn.Linear(hidden_dim, self.attention_dim, bias=False)
        self.W2 = nn.Linear(hidden_dim, self.attention_dim, bias=False)
        self.v = nn.Linear(self.attention_dim, 1, bias=False)

    def forward(self, hidden_states, mask=None):
        """
        Compute attention weights and context vector.

        Args:
            hidden_states: [batch_size, seq_len, hidden_dim] - bidirectional LSTM outputs
            mask: [batch_size, seq_len] - padding mask (1 for padding, 0 for valid)

        Returns:
            context_vector: [batch_size, hidden_dim] - single context vector per sequence
            attention_weights: [batch_size, seq_len] - attention weights
        """
        batch_size, seq_len, hidden_dim = hidden_states.shape

        # Compute alignment scores for each time step
        # hidden_states: [batch_size, seq_len, hidden_dim]
        # We need to compute scores for each position
        # For simplicity, we use the last hidden state as query (can be made learnable)
        # Or we can average all hidden states as query

        # Option: Use average of all hidden states as query
        query = hidden_states.mean(dim=1)  # [batch_size, hidden_dim]

        # Expand query for attention computation
        query_expanded = query.unsqueeze(1).expand(-1, seq_len, -1)  # [batch_size, seq_len, hidden_dim]

        # Compute alignment scores
        # score = v^T * tanh(W1 * query + W2 * hidden_states)
        scores = self.v(
            torch.tanh(self.W1(query_expanded) + self.W2(hidden_states))
        )  # [batch_size, seq_len, 1]
        scores = scores.squeeze(-1)  # [batch_size, seq_len]

        # Apply mask: set padding positions to large negative value
        if mask is not None:
            scores = scores.masked_fill(mask.bool(), float("-inf"))

        # Compute attention weights
        attention_weights = F.softmax(scores, dim=-1)  # [batch_size, seq_len]

        # Compute context vector
        # context = sum(alpha_i * h_i)
        context_vector = torch.sum(
            attention_weights.unsqueeze(-1) * hidden_states, dim=1
        )  # [batch_size, hidden_dim]

        return context_vector, attention_weights


class pepLSTM(nn.Module):
    """LSTM backbone for peptide sequences supporting vanilla, bidirectional, and bidirectional+attention variants."""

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
        super(pepLSTM, self).__init__()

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

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
        )

        # For bidirectional, output dimension is doubled
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim

        # Projection layer to match hidden_dim if needed
        if lstm_output_dim != hidden_dim:
            self.projection = nn.Linear(lstm_output_dim, hidden_dim)
        else:
            self.projection = None

        # Bahdanau attention for bidirectional_attention variant
        if variant == "bidirectional_attention":
            self.attention = BahdanauAttention(
                hidden_dim=lstm_output_dim, attention_dim=attention_dim
            )
            # Project attention context to hidden_dim
            if lstm_output_dim != hidden_dim:
                self.attention_proj = nn.Linear(lstm_output_dim, hidden_dim)
            else:
                self.attention_proj = None
        else:
            self.attention = None
            self.attention_proj = None

        self.dropout = nn.Dropout(dropout)

    def forward(self, seq, mask):
        """Forward pass through LSTM backbone.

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

        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(seq_embd)  # lstm_out: [batch_size, seq_len, lstm_output_dim]

        # Apply mask to LSTM output
        if mask is not None:
            valid_mask = (~mask.bool()).unsqueeze(-1)
            lstm_out = lstm_out * valid_mask

        if self.variant == "vanilla":
            # Return all hidden states
            output = lstm_out

        elif self.variant == "bidirectional":
            # Return all hidden states (already concatenated forward/backward)
            output = lstm_out

        else:  # variant == "bidirectional_attention"
            # Apply Bahdanau attention to get single context vector
            context_vector, attention_weights = self.attention(lstm_out, mask)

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

        lstm_out, (hidden, cell) = self.lstm(seq_embd)

        if mask is not None:
            valid_mask = (~mask.bool()).unsqueeze(-1)
            lstm_out = lstm_out * valid_mask

        if self.variant == "vanilla":
            output = lstm_out
        elif self.variant == "bidirectional":
            output = lstm_out
        else:  # variant == "bidirectional_attention"
            context_vector, attention_weights = self.attention(lstm_out, mask)
            if self.attention_proj is not None:
                context_vector = self.attention_proj(context_vector)
            output = context_vector.unsqueeze(1).expand(-1, self.seq_len, -1)

        if self.projection is not None and self.variant != "bidirectional_attention":
            output = self.projection(output)

        output = self.dropout(output)

        return output
