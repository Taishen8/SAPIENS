"""
LRP (Layer-wise Relevance Propagation) Explainer for Peptide Models

This module provides a clean API for explaining model predictions using LRP.
It handles all the lxt library setup and provides simple functions for:
- Setting up LRP with proper conservation
- Computing per-residue relevance scores
- Generating heatmap visualizations

Usage:
    from utils.lrp_explainer import LRPExplainer
    
    explainer = LRPExplainer(predictor, mode='kcat/Km')
    relevances, predictions = explainer.explain(['HYDDFFER', 'VHVHYSY'])
    explainer.plot_heatmaps(relevances, predictions, ['HYDDFFER', 'VHVHYSY'])
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import operator
from typing import List, Tuple, Optional, Dict
import numpy as np

# Import lxt components
import lxt.explicit.rules as rules
import lxt.explicit.functional as lxt_func
import lxt.explicit.modules as lm
from lxt.explicit.core import Composite
from torch.fx.proxy import Proxy


# =============================================================================
# CRITICAL: Patch lxt's linear_epsilon_fn IMMEDIATELY after import
# This must happen before any lxt operations create references to the original
# =============================================================================
def _apply_linear_epsilon_patch():
    """
    Patch lxt's linear_epsilon_fn.backward for bias conservation.
    
    The original lxt implementation divides by (Wx+b), causing bias to absorb
    relevance. We fix this by dividing by (Wx) only.
    """
    if getattr(lxt_func.linear_epsilon_fn, '_conservation_patched', False):
        return
    
    def patched_linear_backward(ctx, *out_relevance):
        """Bias-conserving LRP-epsilon backward for linear layers."""
        inputs, weight, outputs = ctx.saved_tensors
        epsilon = ctx.epsilon
        
        # CRITICAL FIX: Compute output WITHOUT bias for relevance normalization
        z_no_bias = F.linear(inputs, weight, None)
        
        # Stabilize with epsilon
        z_stabilized = z_no_bias + epsilon * z_no_bias.sign()
        z_stabilized = z_stabilized + (z_stabilized == 0).float() * epsilon
        
        # Compute relevance factor using bias-free output
        relevance_norm = out_relevance[0] / z_stabilized
        
        # Distribute to inputs
        relevance = torch.matmul(relevance_norm, weight).mul_(inputs)
        
        return (relevance, None, None, None)
    
    lxt_func.linear_epsilon_fn.backward = staticmethod(patched_linear_backward)
    lxt_func.linear_epsilon_fn._conservation_patched = True


# NOTE ON SOFTMAX AND LAYERNORM:
# 
# The lxt library (official AttnLRP implementation) uses:
# - Softmax: Deep Taylor Decomposition (Proposition 3.1) - NOT perfectly conservative
# - LayerNorm: Identity on 1/std, epsilon on (x-mean) (Proposition 3.4) - ~97% conservative
#
# These formulas are theoretically grounded and give MEANINGFUL relevance attribution,
# but do NOT guarantee perfect conservation (sum(R_input) = output).
#
# For perfect conservation, we use POST-HOC NORMALIZATION in the explain() method:
# R_input_normalized = R_input * (prediction / sum(R_input))
#
# This preserves relative importance while ensuring conservation.
# The user can choose via the normalize_conservation parameter.

# Apply only the linear bias fix at import time
# This is necessary for both meaningful attribution AND conservation
_apply_linear_epsilon_patch()


class LRPExplainer:
    """
    LRP Explainer for peptide prediction models.
    
    Attributes:
        predictor: The base predictor model
        mode: Prediction head to explain (e.g., 'kcat/Km', 'sa')
        device: Device to run computations on
    """
    
    # Standard amino acid alphabet
    AMINOS = "012AVLIMFWPHKRDESTCYNQGUOXZβ"
    
    def __init__(
        self,
        predictor: nn.Module,
        mode: str = 'kcat/Km',
        device: str = 'cpu',
        seq_length: int = 30
    ):
        """
        Initialize the LRP Explainer.
        
        Args:
            predictor: Trained predictor model
            mode: Which prediction head to explain
            device: Device for computation ('cpu' or 'cuda')
            seq_length: Maximum sequence length
        """
        self.predictor = predictor
        self.mode = mode
        self.device = device
        self.seq_length = seq_length
        self.alphabet = {k: v for v, k in enumerate(self.AMINOS)}
        
        # Get feature names from the embedding layer
        self.feature_names = self._get_feature_names()
        
        # Patch lxt epsilon function for FX tracing compatibility
        self._patch_lxt()
        
        # Create wrapped predictor for LRP
        self.wrapped_predictor = self._create_wrapper()
    
    def _get_feature_names(self) -> List[str]:
        """Get feature names from the predictor's embedding layer."""
        try:
            # Feature names are stored in the ChemphyEmbedding class
            return list(self.predictor.encoder.embedding.chemphy_keys)
        except AttributeError:
            # Fallback to generic names if not available
            num_features = self.predictor.encoder.embedding.chemphy.shape[1]
            return [f'F{i}' for i in range(num_features)]
    
    def get_short_feature_names(self) -> List[str]:
        """Get abbreviated feature names for compact display."""
        # Map of full names to short names
        short_names = {
            'Electron-ion interaction potential': 'EIIP',
            'Hydropathies': 'Hydro',
            'Positive charge': 'Charge+',
            'Negative charge': 'Charge-',
            'Radius': 'Radius',
            'Slopes': 'Slope',
            'Molecular weight': 'MW',
            'Volume': 'Vol',
            'Polarity': 'Polar',
            'pI': 'pI',
        }
        
        result = []
        for name in self.feature_names:
            short = None
            for key, abbr in short_names.items():
                if key.lower() in name.lower():
                    short = abbr
                    break
            result.append(short if short else name[:10])
        return result
        
        # Will be set after registration
        self._registered_predictor = None
        self._is_registered = False
    
    def _patch_lxt(self):
        """Patch lxt's functions for FX tracing compatibility and conservation."""
        @staticmethod
        def patched_epsilon_forward(ctx, fn, epsilon, *inputs):
            requires_grads = []
            has_any_grad = False
            for inp in inputs:
                if isinstance(inp, Proxy):
                    requires_grads.append(True)
                    has_any_grad = True
                else:
                    try:
                        req_grad = bool(inp.requires_grad if hasattr(inp, 'requires_grad') else False)
                        requires_grads.append(req_grad)
                        if req_grad:
                            has_any_grad = True
                    except:
                        requires_grads.append(False)
            if not has_any_grad:
                return fn(*inputs)
            
            def safe_detach(inp, needs_grad):
                if isinstance(inp, Proxy):
                    return inp
                if needs_grad:
                    return inp.detach().requires_grad_()
                return inp
            
            inputs = tuple(safe_detach(inp, req_grad) for inp, req_grad in zip(inputs, requires_grads))
            with torch.enable_grad():
                outputs = fn(*inputs)
            ctx.epsilon, ctx.requires_grads = epsilon, requires_grads
            inputs_to_save = tuple(inputs[i] for i in range(len(inputs)) if requires_grads[i])
            ctx.save_for_backward(*inputs_to_save, outputs)
            return outputs.detach()
        
        rules.epsilon_lrp_fn.forward = patched_epsilon_forward
        
        # Monkey-patch nn modules to use true identity backward for LRP
        self._patch_identity_modules()
    
    def _patch_identity_modules(self):
        """
        Monkey-patch nn.GELU, nn.ReLU, nn.Dropout to use true identity backward.
        
        The lxt FX transformation has a bug where it generates code that calls
        .module(x) directly, bypassing the IdentityRule wrapper. This patch
        fixes that by replacing the forward method of these modules with one
        that uses a custom autograd Function implementing true identity backward.
        """
        
        # Custom autograd function for true identity backward
        class TrueIdentityFunction(torch.autograd.Function):
            """Applies a function in forward, passes relevance unchanged in backward."""
            @staticmethod
            def forward(ctx, input, fn):
                ctx.save_for_backward(input)
                return fn(input)
            
            @staticmethod
            def backward(ctx, grad_output):
                # True identity: just pass the relevance through unchanged
                return grad_output, None
        
        # Patch nn.GELU
        original_gelu_forward = nn.GELU.forward
        def patched_gelu_forward(self, input):
            return TrueIdentityFunction.apply(input, original_gelu_forward.__get__(self, nn.GELU))
        nn.GELU.forward = patched_gelu_forward
        nn.GELU._lrp_patched = True
        
        # Patch nn.ReLU
        original_relu_forward = nn.ReLU.forward
        def patched_relu_forward(self, input):
            return TrueIdentityFunction.apply(input, original_relu_forward.__get__(self, nn.ReLU))
        nn.ReLU.forward = patched_relu_forward
        nn.ReLU._lrp_patched = True
        
        # Patch nn.Dropout (should pass through unchanged anyway, but for consistency)
        original_dropout_forward = nn.Dropout.forward
        def patched_dropout_forward(self, input):
            return TrueIdentityFunction.apply(input, original_dropout_forward.__get__(self, nn.Dropout))
        nn.Dropout.forward = patched_dropout_forward
        
        nn.Dropout._lrp_patched = True
    
    def _create_wrapper(self) -> nn.Module:
        """Create a wrapper module for LRP computation."""
        predictor = self.predictor
        mode = self.mode
        
        # Check if the mode uses a sigmoid (binary classification)
        # If so, we need to use logits instead of sigmoid output for LRP
        is_binary_head = self._is_binary_classification_head(mode)
        
        class PredictorWrapper(nn.Module):
            def __init__(self, pred, m, use_logits):
                super().__init__()
                self.predictor = pred
                self.mode = m
                self.use_logits = use_logits

            def forward(self, seq, mask, chemphy):
                seq = seq.long()
                
                if self.use_logits:
                    # For binary classification, use logits (before sigmoid)
                    # to avoid gradient vanishing from sigmoid saturation
                    return self._forward_with_logits(seq, mask, chemphy)
                else:
                    return self.predictor.forward_from_chemphy(seq, chemphy, mask)[self.mode].unsqueeze(0)
            
            def _forward_with_logits(self, seq, mask, chemphy):
                """Forward pass returning logits instead of sigmoid output."""
                # Get encoded features from encoder
                output = self.predictor.encoder.forward_from_chemphy(seq, chemphy, mask.bool())
                
                # Get the specific head
                head = self.predictor.heads.heads[self.mode]
                
                # Pass through head layers but skip sigmoid
                x = output.flatten(start_dim=1)
                x = head.mlp(x)
                x = head.dropout(x)
                logits = head.output_layer(x)  # Stop before sigmoid
                
                return logits.unsqueeze(0)
        
        wrapper = PredictorWrapper(predictor, mode, is_binary_head)
        wrapper.eval()
        return wrapper
    
    def _is_binary_classification_head(self, mode: str) -> bool:
        """Check if the prediction head uses sigmoid (binary classification)."""
        try:
            head = self.predictor.heads.heads[mode]
            # Check if the head has a sigmoid layer
            return hasattr(head, 'sigmoid') and head.sigmoid is not None
        except (KeyError, AttributeError):
            return False
    
    def _format_title(self, seq_str: str, prediction: float) -> str:
        """Format plot title, showing probability for binary classification."""
        if self._is_binary_classification_head(self.mode):
            import math
            prob = 1.0 / (1.0 + math.exp(-prediction))
            return f'{seq_str} | Prob: {prob:.4f} (logit: {prediction:.2f})'
        else:
            return f'{seq_str} | Prediction: {prediction:.4f}'
    
    def _get_composite(self) -> Composite:
        """Create the LRP Composite with all necessary rules."""
        # Import model-specific modules
        from models.backbones.transformers import RelevanceStopper
        from models.backbones.transformer import Identity
        
        def patched_softmax(input, dim, dtype=None, temperature=1.0, inplace=False, _stacklevel=None):
            return lxt_func.softmax(input, dim, dtype, temperature, inplace)
        
        return Composite({
            # Module rules
            nn.Linear: lm.LinearEpsilon,
            nn.ReLU: rules.IdentityRule,
            nn.GELU: rules.IdentityRule,
            nn.Dropout: rules.IdentityRule,
            nn.LayerNorm: lm.LayerNormEpsilon,
            RelevanceStopper: rules.StopRelevanceRule,
            Identity: rules.IdentityRule,
            # Functional operations
            operator.add: lxt_func.add2,
            torch.add: lxt_func.add2,
            operator.mul: lxt_func.mul2,
            torch.mul: lxt_func.mul2,
            torch.nn.functional.softmax: patched_softmax,
            torch.matmul: lxt_func.matmul,
            torch.bmm: lxt_func.matmul,
            F.normalize: lxt_func.normalize,
            F.relu: rules.IdentityRule,
            F.gelu: rules.IdentityRule,
            F.dropout: rules.IdentityRule,
        })
    
    def _encode_sequences(self, seq_strs: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode sequence strings to tensors."""
        seqs, masks = [], []
        for seq_str in seq_strs:
            seq = torch.ones(self.seq_length + 2, dtype=torch.long)
            mask = torch.zeros(self.seq_length + 2, dtype=torch.bool)
            for i, c in enumerate(seq_str):
                seq[i + 1] = self.alphabet[c]
            seq[0], seq[len(seq_str) + 1] = 1, 2  # [CLS] and [SEP]
            mask[:len(seq_str) + 2] = 0
            seqs.append(seq)
            masks.append(mask)
        return torch.stack(seqs).to(self.device), torch.stack(masks).to(self.device)
    
    def register(self, dummy_sequences: Optional[List[str]] = None):
        """
        Register the model with lxt for LRP computation.
        
        Args:
            dummy_sequences: Sequences to use for tracing (default: ['HYDDFFER', 'TTDDHCQEF'])
        """
        if dummy_sequences is None:
            dummy_sequences = ['HYDDFFER', 'TTDDHCQEF']
        
        seqs, masks = self._encode_sequences(dummy_sequences)
        chemphys = F.embedding(seqs, self.predictor.encoder.embedding.chemphy)
        
        dummy_inputs = {
            'seq': seqs,
            'mask': masks.bool(),
            'chemphy': chemphys.float()
        }
        
        composite = self._get_composite()
        self._registered_predictor = composite.register(self.wrapped_predictor, dummy_inputs)
        self._is_registered = True
    
    def explain(
        self,
        seq_strs: List[str],
        return_per_position: bool = True,
        normalize_conservation: bool = True
    ) -> Tuple[List[torch.Tensor], List[float]]:
        """
        Compute LRP explanations for sequences.
        
        Uses AttnLRP's theoretically grounded formulas (lxt library):
        - Linear layers: bias-free epsilon rule (fixes conservation, Section A.2.1)
        - Softmax: Deep Taylor Decomposition (Proposition 3.1) - meaningful but NOT conservative
        - LayerNorm: Identity on 1/std, epsilon on (x-mean) (Proposition 3.4) - ~97% conservative
        - GELU/ReLU/Dropout: identity rule
        
        For perfect conservation (sum(R_input) = prediction), use normalize_conservation=True
        which applies post-hoc scaling while preserving relative feature importance.
        
        Args:
            seq_strs: List of peptide sequences to explain
            return_per_position: If True, return relevance summed per position
            normalize_conservation: If True, scale relevances so sum equals prediction.
                                   True = perfect conservation (recommended)
                                   False = raw AttnLRP output (may not conserve)
        
        Returns:
            relevances: List of relevance tensors (one per sequence)
            predictions: List of prediction values
        """
        if not self._is_registered:
            self.register()
        
        seqs, masks = self._encode_sequences(seq_strs)
        chemphys = F.embedding(seqs, self.predictor.encoder.embedding.chemphy)
        
        relevances = []
        predictions = []
        
        for seq, mask, chemphy, seq_str in zip(seqs, masks, chemphys, seq_strs):
            seq = seq.detach().unsqueeze(0)
            mask = mask.detach().unsqueeze(0)
            chemphy = chemphy.detach().unsqueeze(0).requires_grad_()
            
            pred = self._registered_predictor(seq, mask, chemphy)
            pred_value = pred.item()
            
            # Use gradient=1.0 for LRP (standard approach)
            # With proper conservative rules, relevance should sum to output value
            pred.backward(gradient=torch.ones_like(pred))
            
            predictions.append(pred_value)
            
            # Get relevance
            grad = chemphy.grad[0].detach()
            if return_per_position:
                # Sum over features for each position, keep only sequence positions
                seq_len = len(seq_str)
                relevance = grad[1:seq_len+1]  # Skip [CLS], keep sequence positions
            else:
                relevance = grad
            
            # Post-hoc normalization for perfect conservation
            # AttnLRP's softmax/layernorm formulas don't perfectly conserve
            # This scaling preserves relative importance while ensuring sum(R) = prediction
            if normalize_conservation:
                rel_sum = relevance.sum()
                if rel_sum.abs() > 1e-10:
                    relevance = relevance * (pred_value / rel_sum)
            
            relevances.append(relevance)
            
            # Clear ALL gradients thoroughly
            self._clear_all_gradients()
        
        return relevances, predictions
    
    def _clear_all_gradients(self):
        """Clear all gradients in the model to ensure consistent results."""
        # Clear parameter gradients
        for param in self._registered_predictor.parameters():
            if param.grad is not None:
                param.grad = None
        
        # Also zero gradients using zero_grad for thoroughness
        self._registered_predictor.zero_grad(set_to_none=True)
    
    def plot_heatmap(
        self,
        relevance: torch.Tensor,
        prediction: float,
        seq_str: str,
        ax=None,
        cmap: str = 'coolwarm',
        show_colorbar: bool = True,
        show_feature_names: bool = True,
        use_short_names: bool = True,
        rotate_feature_labels: int = 45
    ):
        """
        Plot a heatmap of relevance scores.
        
        Args:
            relevance: Relevance tensor [seq_len, features] or [seq_len]
            prediction: Model prediction value
            seq_str: Sequence string
            ax: Matplotlib axis (creates new figure if None)
            cmap: Colormap name
            show_colorbar: Whether to show colorbar
            show_feature_names: Whether to show feature names on x-axis
            use_short_names: Whether to use abbreviated feature names
            rotate_feature_labels: Rotation angle for feature labels (degrees)
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        if ax is None:
            fig, ax = plt.subplots(figsize=(max(10, len(self.feature_names) * 0.8), max(2, len(seq_str) * 0.5)))
        
        # Handle different relevance shapes
        if relevance.dim() == 1:
            data = relevance.unsqueeze(1).numpy()
            feature_names = ['Sum']
        else:
            data = relevance.numpy()
            feature_names = self.get_short_feature_names() if use_short_names else self.feature_names
        
        vmax = np.abs(data).max()
        sns.heatmap(data, ax=ax, cmap=cmap, vmin=-vmax, vmax=vmax, 
                    cbar=show_colorbar, center=0)
        
        # Y-axis: residue labels
        ax.set_ylabel('Residue')
        ax.set_yticks(np.arange(len(seq_str)) + 0.5)
        ax.set_yticklabels(list(seq_str))
        
        # X-axis: feature names
        if show_feature_names and len(feature_names) > 1:
            ax.set_xticks(np.arange(len(feature_names)) + 0.5)
            ax.set_xticklabels(feature_names, rotation=rotate_feature_labels, ha='right', fontsize=9)
            ax.set_xlabel('Chemical-Physical Features')
        else:
            ax.set_xlabel(f'Features')
        
        ax.set_title(self._format_title(seq_str, prediction))
        
        return ax
    
    def plot_heatmaps(
        self,
        relevances: List[torch.Tensor],
        predictions: List[float],
        seq_strs: List[str],
        figsize: Tuple[int, int] = None,
        title: str = None,
        show_feature_names: bool = True,
        use_short_names: bool = True,
        rotate_feature_labels: int = 45,
        consistent_colorscale: bool = True,
        ncols: int = 1
    ):
        """
        Plot heatmaps for multiple sequences.
        
        Args:
            relevances: List of relevance tensors
            predictions: List of predictions
            seq_strs: List of sequence strings
            figsize: Figure size (auto-calculated if None)
            title: Overall title for the figure
            show_feature_names: Whether to show feature names on x-axis
            use_short_names: Whether to use abbreviated feature names
            rotate_feature_labels: Rotation angle for feature labels (degrees)
            consistent_colorscale: If True, use same color scale for all heatmaps
                                   (important for comparing repeated sequences)
            ncols: Number of columns in the grid layout (default: 1)
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        import math
        
        n = len(seq_strs)
        num_features = len(self.feature_names) if relevances[0].dim() > 1 else 1
        
        # Calculate grid dimensions
        nrows = math.ceil(n / ncols)
        
        if figsize is None:
            width_per_col = max(6, num_features * 0.5) if show_feature_names else 6
            height_per_row = 2.5
            figsize = (width_per_col * ncols, height_per_row * nrows)
        
        fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
        axs_flat = axs.flatten()
        
        # Calculate global vmax for consistent color scale
        if consistent_colorscale:
            global_vmax = max(np.abs(rel.numpy()).max() for rel in relevances)
        else:
            global_vmax = None
        
        for i, (rel, pred, seq_str) in enumerate(zip(relevances, predictions, seq_strs)):
            ax = axs_flat[i]
            row_idx = i // ncols
            is_bottom_row = (row_idx == nrows - 1) or (i + ncols >= n)
            # Show feature names only on bottom row plots
            show_names = show_feature_names and is_bottom_row
            self._plot_heatmap_internal(
                rel, pred, seq_str, ax=ax, 
                show_feature_names=show_names,
                use_short_names=use_short_names,
                rotate_feature_labels=rotate_feature_labels,
                vmax_override=global_vmax
            )
        
        # Hide empty subplots if n is not divisible by ncols
        for i in range(n, len(axs_flat)):
            axs_flat[i].axis('off')
        
        if title:
            fig.suptitle(title, fontsize=14)
        
        plt.tight_layout()
        return fig, axs
    
    def _plot_heatmap_internal(
        self,
        relevance: torch.Tensor,
        prediction: float,
        seq_str: str,
        ax,
        show_feature_names: bool = True,
        use_short_names: bool = True,
        rotate_feature_labels: int = 45,
        vmax_override: float = None
    ):
        """Internal method for plotting with optional vmax override."""
        import seaborn as sns
        
        # Handle different relevance shapes
        if relevance.dim() == 1:
            data = relevance.unsqueeze(1).numpy()
            feature_names = ['Sum']
        else:
            data = relevance.numpy()
            feature_names = self.get_short_feature_names() if use_short_names else self.feature_names
        
        vmax = vmax_override if vmax_override is not None else np.abs(data).max()
        sns.heatmap(data, ax=ax, cmap='coolwarm', vmin=-vmax, vmax=vmax, 
                    cbar=True, center=0)
        
        # Y-axis: residue labels
        ax.set_ylabel('Residue')
        ax.set_yticks(np.arange(len(seq_str)) + 0.5)
        ax.set_yticklabels(list(seq_str))
        
        # X-axis: feature names
        if show_feature_names and len(feature_names) > 1:
            ax.set_xticks(np.arange(len(feature_names)) + 0.5)
            ax.set_xticklabels(feature_names, rotation=rotate_feature_labels, ha='right', fontsize=9)
            ax.set_xlabel('Chemical-Physical Features')
        else:
            ax.set_xlabel(f'Features')
        
        ax.set_title(self._format_title(seq_str, prediction))
    
    def get_summary(
        self,
        relevances: List[torch.Tensor],
        predictions: List[float],
        seq_strs: List[str]
    ) -> Dict:
        """
        Get summary statistics for explanations.
        
        Args:
            relevances: List of relevance tensors
            predictions: List of predictions
            seq_strs: List of sequence strings
        
        Returns:
            Dictionary with summary statistics
        """
        is_binary = self._is_binary_classification_head(self.mode)
        
        summaries = []
        for rel, pred, seq_str in zip(relevances, predictions, seq_strs):
            rel_sum = rel.sum().item()
            rel_abs = rel.abs().sum().item()
            
            summary = {
                'sequence': seq_str,
                'prediction': pred,
                'relevance_sum': rel_sum,
                'relevance_abs': rel_abs,
                'conservation_ratio': rel_sum / pred if pred != 0 else float('inf'),
            }
            
            # For binary classification, also show probability
            if is_binary:
                import math
                prob = 1.0 / (1.0 + math.exp(-pred))  # sigmoid
                summary['probability'] = prob
                summary['prediction_type'] = 'logit'
            else:
                summary['prediction_type'] = 'value'
            
            summaries.append(summary)
        return summaries


def create_explainer(
    model_path: str,
    mode: str = 'kcat/Km',
    device: str = 'cpu'
) -> LRPExplainer:
    """
    Convenience function to create an LRP explainer from a saved model.
    
    Args:
        model_path: Path to saved model weights
        mode: Prediction head to explain
        device: Device for computation
    
    Returns:
        Configured LRPExplainer instance
    """
    from training.config import TrainingConfig, ModelConfig
    from training.model_factory import ModelFactory
    
    config_params = {
        "training_mode": 'pareto',
        "device": device,
        "batch_size": 4096,
    }
    
    training_config = TrainingConfig(config_params)
    model_config = ModelConfig(training_config, kcat_km_mode="regression")
    
    predictor = ModelFactory.create_model(training_config, model_config)
    model_dict = torch.load(model_path, weights_only=False, map_location=device)
    predictor.load_state_dict(model_dict)
    predictor.eval()
    
    explainer = LRPExplainer(predictor, mode=mode, device=device)
    explainer.register()
    
    return explainer

