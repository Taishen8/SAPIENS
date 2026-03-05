import torch.nn as nn
import torch
from data.datasets.dataset import alphabet

import torch
import math
import torch.nn as nn
import polars as pl
import torch.nn.functional as F

from models.backbones.transformer import Transformer


class RelevanceStopper(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        return x


class ChemphyEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, feature_file, seq_len=30, position_embd=True, pos_embd_n=10000):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.seq_len = seq_len
        self.position_embd = position_embd
        self.pos_embd_n = pos_embd_n

        # Learnable embeddings for special tokens (0: pad, 1: [CLS], 2: [SEP])
        self.special_token_embeddings = nn.Embedding(3, embedding_dim)
        
        # Positional embedding (moved from pepTransformer)
        pos_embd_tensor = torch.zeros((seq_len, embedding_dim))
        if not position_embd:
            # Learnable positional embeddings (zero-initialized)
            self.pos_embd = nn.Parameter(pos_embd_tensor.unsqueeze(0))
        else:
            # Sinusoidal positional embeddings (fixed)
            for k in range(seq_len):
                for i in range(int(embedding_dim / 2)):
                    denominator = pos_embd_n ** ((2 * i) / embedding_dim)
                    pos_embd_tensor[k, 2 * i] = math.sin(k / denominator)
                    pos_embd_tensor[k, 2 * i + 1] = math.cos(k / denominator)
            pos_embd_tensor = pos_embd_tensor.flip(dims=[-1])
            self.pos_embd = nn.Parameter(pos_embd_tensor.unsqueeze(0), requires_grad=False)

        sp = pl.read_csv(feature_file)

        property_dict = {}
        chemphy_keys = set()

        for row in sp.rows(named=True):
            for aa, v in row.items():
                if aa != 'Type':
                    property_dict[(row['Type'], aa)] = v
                    chemphy_keys.add(row['Type'])

        chemphy_keys = sorted(list(chemphy_keys))

        chemphy_arr = []

        for aa in alphabet:
            chemphy_arr.append([])
            for key in chemphy_keys:
                chemphy_arr[-1].append(property_dict.get((key, aa), 0))

        chemphy_tensor = torch.tensor(chemphy_arr, dtype=torch.float32)
        chemphy_tensor = (chemphy_tensor - chemphy_tensor.mean(dim=0)) / chemphy_tensor.std(dim=0)
        self.chemphy_keys = chemphy_keys
        self.chemphy = nn.Parameter(chemphy_tensor, requires_grad=False)
        self.chemphy_linear = nn.Linear(self.chemphy.shape[1], embedding_dim)
    
    def forward(self, input):
        # Extract chemical-physical features and delegate to forward_from_chemphy
        chemphy = F.embedding(input, self.chemphy)
        return self.forward_from_chemphy(input, chemphy)

    def forward_from_chemphy(self, input, chemphy):
        # Create mask for special tokens (0: pad, 1: [CLS], 2: [SEP])
        is_special_token = input < 3
        
        # Get embeddings for special tokens
        special_embeddings = self.special_token_embeddings(torch.clamp(input, max=2))
        
        # Get embeddings from provided chemical-physical properties
        chemphy_embeddings = self.chemphy_linear(chemphy)
        
        # Blend: use special embeddings for special tokens, chemphy for amino acids
        embeddings = torch.where(
            is_special_token.unsqueeze(-1),
            special_embeddings,
            chemphy_embeddings
        )
        
        # Add positional embeddings
        embeddings = embeddings + self.pos_embd[:, : embeddings.shape[1]]
        return embeddings


class pepTransformer(nn.Module):
    def __init__(
        self,
        input_dim=20,  # vocal size
        hidden_dim=32,
        dim_feedforward=128,
        n_en=2,
        n_de=2,
        num_heads=10,
        dropout=0.2,
        activation="gelu",
        seq_len=30,
        position_embd=True,
        pos_embd_n=10000,
        feature_file=None,
        # Legacy parameters (kept for compatibility but not used)
        use_noise=False,
        use_chemphy=False,
        embd_type="chemphy",
    ):
        super(pepTransformer, self).__init__()
        if feature_file is None:
            raise ValueError("feature_file must be provided for ChemphyEmbedding")
        
        self.embedding = ChemphyEmbedding(
            input_dim,
            hidden_dim,
            seq_len=seq_len,
            position_embd=position_embd,
            pos_embd_n=pos_embd_n,
            feature_file=feature_file,
        )
        
        self.transformer = Transformer(
            d_model=hidden_dim,
            nhead=num_heads,
            num_encoder_layers=n_en,
            num_decoder_layers=n_de,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
        )
        self.d_out = hidden_dim
        self.seq_len = seq_len
        self.relevance_stopper = RelevanceStopper()

    def forward(self, seq, mask):
        seq_embd = self.embedding(seq)
        output = self.transformer(
            seq_embd,
            seq_embd,
            src_key_padding_mask=mask.bool(),
            tgt_key_padding_mask=mask.bool(),
        )
        for i in range(output.shape[0]):
            if torch.isnan(output[i]).sum() != 0:
                print(seq_embd[i])
                print(mask[i])
        return output

    def forward_from_chemphy(self, seq, chemphy, mask):
        mask = self.relevance_stopper(mask)
        seq = self.relevance_stopper(seq)
        seq_embd = self.embedding.forward_from_chemphy(seq, chemphy)
        output = self.transformer(
            seq_embd,
            seq_embd,
            src_key_padding_mask=mask.bool(),
            tgt_key_padding_mask=mask.bool(),
        )
        return output


class BasePredictionHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.dropout(x)
        return self.mlp(x)


class BinaryPredictionHead(BasePredictionHead):
    def __init__(
        self, input_dim, hidden_dim=256, dropout=0.2, use_logic_norm=False, tau=0.05
    ):
        super().__init__(input_dim, hidden_dim, dropout)
        self.output_layer = nn.Linear(hidden_dim // 2, 1 if not use_logic_norm else 2)
        self.sigmoid = nn.Sigmoid()
        self.use_logic_norm = use_logic_norm
        self.tau = tau

    def forward(self, x):
        x = super().forward(x)
        logits = self.output_layer(x)
        if self.use_logic_norm:
            norm = torch.norm(logits, p=2, dim=-1, keepdim=True) * self.tau
            logits = logits / (norm + 1e-7)
        return self.sigmoid(logits)


class RegressionPredictionHead(BasePredictionHead):
    def __init__(self, input_dim, output_dim=1, hidden_dim=256, dropout=0.2):
        super().__init__(input_dim, hidden_dim, dropout)
        self.output_layer = nn.Linear(hidden_dim // 2, output_dim)

    def forward(self, x):
        x = super().forward(x)
        return self.output_layer(x)


class ClassificationPredictionHead(BasePredictionHead):
    def __init__(
        self,
        input_dim,
        num_classes,
        hidden_dim=256,
        dropout=0.2,
        use_logic_norm=False,
        tau=0.05,
        softmax_out=False,
    ):
        super().__init__(input_dim, hidden_dim, dropout)
        self.output_layer = nn.Linear(hidden_dim // 2, num_classes)
        self.use_logic_norm = use_logic_norm
        self.tau = tau
        self.softmax_out = softmax_out

    def forward(self, x):
        x = super().forward(x)
        logits = self.output_layer(x)
        if self.use_logic_norm:
            norm = torch.norm(logits, p=2, dim=-1, keepdim=True) * self.tau
            logits = logits / (norm + 1e-7)
        if self.softmax_out:
            return F.softmax(logits, dim=-1)
        return logits


class TokenWisePredictionHead(nn.Module):
    def __init__(
        self,
        input_dim,
        prediction_type="binary",
        num_classes=None,
        hidden_dim=256,
        dropout=0.2,
        use_logic_norm=False,
    ):
        super().__init__()
        self.prediction_type = prediction_type

        if prediction_type == "binary":
            self.head = BinaryPredictionHead(
                input_dim, hidden_dim, dropout, use_logic_norm=use_logic_norm
            )
        elif prediction_type == "regression":
            self.head = RegressionPredictionHead(input_dim, 1, hidden_dim, dropout)
        elif prediction_type == "classification":
            assert (
                num_classes is not None
            ), "num_classes must be specified for classification"
            self.head = ClassificationPredictionHead(
                input_dim, num_classes, hidden_dim, dropout
            )
        else:
            raise ValueError(f"Unknown prediction type: {prediction_type}")

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        batch_size, seq_len, _ = x.shape
        # Reshape to (batch_size * seq_len, input_dim)
        x_reshaped = x.reshape(-1, x.size(-1))
        # Apply prediction head
        predictions = self.head(x_reshaped)
        # Reshape back to (batch_size, seq_len, output_dim)
        output_dim = (
            1
            if self.prediction_type in ["binary", "regression"]
            else predictions.size(-1)
        )
        predictions = predictions.reshape(batch_size, seq_len, output_dim)
        return predictions


class MultiTaskPredictionHead(nn.Module):
    def __init__(
        self, input_dim, token_input_dim, task_configs, hidden_dim=256, dropout=0.5
    ):
        """
        task_configs: list of dicts, each containing:
            - name: str, task name
            - type: str, one of ["binary", "regression", "classification"]
            - num_classes: int, required for classification tasks
            - token_wise: bool, whether the task is token-wise or sequence-wise
            - use_logic_norm: bool, optional, whether to use logic-norm for binary tasks
        """
        super().__init__()
        self.heads = nn.ModuleDict()

        for task in task_configs:
            if task["token_wise"]:
                self.heads[task["name"]] = TokenWisePredictionHead(
                    input_dim=token_input_dim,
                    prediction_type=task["type"],
                    num_classes=task.get("num_classes"),
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                    use_logic_norm=task.get("use_logic_norm", False),
                )
            else:
                if task["type"] == "binary":
                    self.heads[task["name"]] = BinaryPredictionHead(
                        input_dim,
                        hidden_dim,
                        dropout,
                        use_logic_norm=task.get("use_logic_norm", False),
                    )
                elif task["type"] == "regression":
                    self.heads[task["name"]] = RegressionPredictionHead(
                        input_dim, 1, hidden_dim, dropout
                    )
                elif task["type"] == "classification":
                    self.heads[task["name"]] = ClassificationPredictionHead(
                        input_dim, task["num_classes"], hidden_dim, dropout
                    )

    def forward(self, x):
        return {name: head(x).squeeze() for name, head in self.heads.items()}


class Predictor(nn.Module):
    def __init__(
        self,
        encoder,
        head_config,
        flatten=False,
        hidden_dim=256,
        dropout=0.5,
        dim_feedforward=128,
    ):
        super().__init__()
        self.encoder = encoder
        input_dim = encoder.d_out
        token_input_dim = input_dim
        if flatten:
            input_dim *= encoder.seq_len
        self.heads = MultiTaskPredictionHead(
            input_dim,
            token_input_dim,
            head_config,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.flatten = flatten
        self.d_in = input_dim

    def forward(self, seq, mask, return_output=False):
        output = self.encoder(
            seq, mask.bool()
        )  # shape: (batch_size, seq_len, hidden_dim)

        # For each head, check if it's token-wise or not
        results = {}
        for name, head in self.heads.heads.items():
            if isinstance(head, TokenWisePredictionHead):
                # For token-wise prediction, use all token embeddings
                results[name] = head(output).squeeze()
            else:
                # For sequence-level prediction, either flatten or use first token
                if self.flatten:
                    flattened = output.reshape(output.shape[0], -1)
                    results[name] = head(flattened).squeeze()
                else:
                    results[name] = head(output[:, 0, :]).squeeze()

        if return_output:
            return results, output
        return results

    def forward_from_chemphy(self, seq, chemphy, mask, return_output=False):
        output = self.encoder.forward_from_chemphy(seq, chemphy, mask.bool())
        results = {}
        for name, head in self.heads.heads.items():
            if isinstance(head, TokenWisePredictionHead):
                # For token-wise prediction, use all token embeddings
                results[name] = head(output).squeeze()
            else:
                # For sequence-level prediction, either flatten or use first token
                if self.flatten:
                    flattened = output.reshape(output.shape[0], -1)
                    results[name] = head(flattened).squeeze()
                else:
                    results[name] = head(output[:, 0, :]).squeeze()
        if return_output:
            return results, output
        return results

