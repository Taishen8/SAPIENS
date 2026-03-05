import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Union

from models.backbones.transformers import ChemphyEmbedding, RelevanceStopper


class pepCNN(nn.Module):
    """CNN backbone for peptide sequences supporting 1D and 2D variants."""

    def __init__(
        self,
        input_dim=20,
        hidden_dim=32,
        seq_len=30,
        variant="1d",  # "1d" or "2d"
        num_layers=3,
        kernel_sizes=None,  # List of kernel sizes per layer
        channels=None,  # List of output channels per layer
        pool_sizes=None,  # List of pooling sizes per layer (optional)
        dropout=0.2,
        activation="relu",
        padding="same",
        batch_norm=False,
        position_embd=True,
        pos_embd_n=10000,
        feature_file=None,
        # Legacy parameters (kept for compatibility)
        use_noise=False,
        use_chemphy=False,
        embd_type="chemphy",
    ):
        super(pepCNN, self).__init__()

        if feature_file is None:
            raise ValueError("feature_file must be provided for ChemphyEmbedding")

        if variant not in ["1d", "2d"]:
            raise ValueError(f"variant must be '1d' or '2d', got {variant}")

        if kernel_sizes is None:
            kernel_sizes = [3] * num_layers
        if channels is None:
            channels = [hidden_dim] * num_layers
        if pool_sizes is None:
            pool_sizes = [None] * num_layers

        if len(kernel_sizes) != num_layers:
            raise ValueError(
                f"kernel_sizes length ({len(kernel_sizes)}) must match num_layers ({num_layers})"
            )
        if len(channels) != num_layers:
            raise ValueError(
                f"channels length ({len(channels)}) must match num_layers ({num_layers})"
            )
        if len(pool_sizes) != num_layers:
            raise ValueError(
                f"pool_sizes length ({len(pool_sizes)}) must match num_layers ({num_layers})"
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

        # Activation function
        if activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "tanh":
            self.activation = nn.Tanh()
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        # Build CNN layers
        self.conv_layers = nn.ModuleList()
        self.pool_layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList() if batch_norm else None
        self.dropout_layers = nn.ModuleList()

        if variant == "1d":
            in_channels = hidden_dim
            for i in range(num_layers):
                # Conv1D layer
                padding_val = (
                    kernel_sizes[i] // 2 if padding == "same" else 0
                )  # Simple same padding
                conv = nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=channels[i],
                    kernel_size=kernel_sizes[i],
                    padding=padding_val,
                )
                self.conv_layers.append(conv)

                # Pooling (optional)
                if pool_sizes[i] is not None and pool_sizes[i] > 1:
                    pool = nn.AvgPool1d(kernel_size=pool_sizes[i])
                    self.pool_layers.append(pool)
                else:
                    self.pool_layers.append(None)

                # Batch normalization (optional)
                if batch_norm:
                    self.bn_layers.append(nn.BatchNorm1d(channels[i]))

                # Dropout
                self.dropout_layers.append(nn.Dropout(dropout))

                in_channels = channels[i]

            # Final projection to ensure output dimension matches hidden_dim
            if channels[-1] != hidden_dim:
                self.final_proj = nn.Conv1d(channels[-1], hidden_dim, kernel_size=1)
            else:
                self.final_proj = None

        else:  # variant == "2d"
            # For 2D CNN, we reshape [batch, seq_len, hidden_dim] to [batch, hidden_dim, sqrt_seq, sqrt_seq]
            # We'll use a more practical approach: treat it as 2D with height=seq_len, width=hidden_dim
            in_channels = 1  # Treat embedding as 1 channel input
            for i in range(num_layers):
                # Conv2D layer
                padding_val = (
                    kernel_sizes[i] // 2 if padding == "same" else 0
                )  # Simple same padding
                conv = nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=channels[i],
                    kernel_size=(kernel_sizes[i], kernel_sizes[i]),
                    padding=padding_val,
                )
                self.conv_layers.append(conv)

                # Pooling (optional)
                if pool_sizes[i] is not None and pool_sizes[i] > 1:
                    pool = nn.AvgPool2d(kernel_size=pool_sizes[i])
                    self.pool_layers.append(pool)
                else:
                    self.pool_layers.append(None)

                # Batch normalization (optional)
                if batch_norm:
                    self.bn_layers.append(nn.BatchNorm2d(channels[i]))

                # Dropout
                self.dropout_layers.append(nn.Dropout(dropout))

                in_channels = channels[i]

            # Final projection to ensure output dimension matches hidden_dim
            # We'll need to reshape and project back to [batch, seq_len, hidden_dim]
            self.final_proj = nn.Linear(channels[-1], hidden_dim)

    def forward(self, seq, mask):
        """Forward pass through CNN backbone.

        Args:
            seq: Integer token sequence [batch_size, seq_len]
            mask: Padding mask [batch_size, seq_len] (1 for padding, 0 for valid tokens)

        Returns:
            Output tensor [batch_size, seq_len, hidden_dim]
        """
        # Embedding
        seq_embd = self.embedding(seq)  # [batch_size, seq_len, hidden_dim]

        if self.variant == "1d":
            # Transpose for Conv1D: [batch, seq_len, hidden_dim] -> [batch, hidden_dim, seq_len]
            x = seq_embd.transpose(1, 2)  # [batch, hidden_dim, seq_len]

            # Apply CNN layers
            for i in range(self.num_layers):
                x = self.conv_layers[i](x)
                if self.bn_layers is not None:
                    x = self.bn_layers[i](x)
                x = self.activation(x)
                if self.pool_layers[i] is not None:
                    x = self.pool_layers[i](x)
                x = self.dropout_layers[i](x)

            # Final projection if needed
            if self.final_proj is not None:
                x = self.final_proj(x)

            # Transpose back: [batch, hidden_dim, seq_len] -> [batch, seq_len, hidden_dim]
            x = x.transpose(1, 2)

            # Ensure output sequence length matches input (may be different due to pooling)
            if x.size(1) != self.seq_len:
                # Interpolate or pad to match seq_len
                x = F.interpolate(
                    x.transpose(1, 2),
                    size=self.seq_len,
                    mode="linear",
                    align_corners=False,
                ).transpose(1, 2)

        else:  # variant == "2d"
            # Reshape for Conv2D: [batch, seq_len, hidden_dim] -> [batch, 1, seq_len, hidden_dim]
            x = seq_embd.unsqueeze(1)  # [batch, 1, seq_len, hidden_dim]

            # Apply CNN layers
            for i in range(self.num_layers):
                x = self.conv_layers[i](x)
                if self.bn_layers is not None:
                    x = self.bn_layers[i](x)
                x = self.activation(x)
                if self.pool_layers[i] is not None:
                    x = self.pool_layers[i](x)
                x = self.dropout_layers[i](x)

            # Reshape back to [batch, seq_len, hidden_dim]
            # x shape: [batch, channels, seq_h, seq_w]
            batch_size, channels, seq_h, seq_w = x.shape
            
            # Apply final projection to get hidden_dim channels
            # Reshape to [batch, channels, seq_h * seq_w] then transpose and project
            x = x.reshape(batch_size, channels, seq_h * seq_w)  # [batch, channels, seq_h*seq_w]
            x = x.permute(0, 2, 1)  # [batch, seq_h*seq_w, channels]
            x = x.reshape(batch_size * seq_h * seq_w, channels)
            x = self.final_proj(x)  # [batch * seq_h * seq_w, hidden_dim]
            x = x.reshape(batch_size, seq_h * seq_w, self.hidden_dim)

            # Interpolate to match seq_len if needed
            if x.size(1) != self.seq_len:
                x = F.interpolate(
                    x.transpose(1, 2),
                    size=self.seq_len,
                    mode="linear",
                    align_corners=False,
                ).transpose(1, 2)

        return x

    def forward_from_chemphy(self, seq, chemphy, mask):
        """Forward pass using pre-computed chemphy features."""
        mask = self.relevance_stopper(mask)
        seq = self.relevance_stopper(seq)
        seq_embd = self.embedding.forward_from_chemphy(seq, chemphy)

        if self.variant == "1d":
            x = seq_embd.transpose(1, 2)

            for i in range(self.num_layers):
                x = self.conv_layers[i](x)
                if self.bn_layers is not None:
                    x = self.bn_layers[i](x)
                x = self.activation(x)
                if self.pool_layers[i] is not None:
                    x = self.pool_layers[i](x)
                x = self.dropout_layers[i](x)

            if self.final_proj is not None:
                x = self.final_proj(x)

            x = x.transpose(1, 2)

            if x.size(1) != self.seq_len:
                x = F.interpolate(
                    x.transpose(1, 2),
                    size=self.seq_len,
                    mode="linear",
                    align_corners=False,
                ).transpose(1, 2)

        else:  # variant == "2d"
            x = seq_embd.unsqueeze(1)

            for i in range(self.num_layers):
                x = self.conv_layers[i](x)
                if self.bn_layers is not None:
                    x = self.bn_layers[i](x)
                x = self.activation(x)
                if self.pool_layers[i] is not None:
                    x = self.pool_layers[i](x)
                x = self.dropout_layers[i](x)

            batch_size, channels, seq_h, seq_w = x.shape
            x = x.reshape(batch_size, channels, seq_h * seq_w)
            x = x.permute(0, 2, 1)
            x = x.reshape(batch_size * seq_h * seq_w, channels)
            x = self.final_proj(x)
            x = x.reshape(batch_size, seq_h * seq_w, self.hidden_dim)

            if x.size(1) != self.seq_len:
                x = F.interpolate(
                    x.transpose(1, 2),
                    size=self.seq_len,
                    mode="linear",
                    align_corners=False,
                ).transpose(1, 2)

        return x
