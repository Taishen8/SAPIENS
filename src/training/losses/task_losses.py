import torch
import torch.nn as nn
from .base import Loss
import numpy as np


class SALoss(Loss):
    def __init__(self, mode="binary", class_weights=None):
        super().__init__("sa")
        self.mode = mode
        self.class_weights = class_weights

        if class_weights is not None:
            if mode == "binary":
                # For binary classification, class_weights should be [neg_weight, pos_weight]
                self.bce = nn.BCELoss(reduction="none")
            elif mode == "classification":
                # For multi-class, pass weights to CrossEntropyLoss
                weights_tensor = torch.FloatTensor(class_weights)
                self.ce = nn.CrossEntropyLoss(weight=weights_tensor, reduction="mean")
        else:
            self.bce = nn.BCELoss(reduction="mean")
            self.ce = nn.CrossEntropyLoss(reduction="mean")

    def __call__(self, pred, target):
        mask = target != -1
        if not mask.any():
            self._last_loss = torch.tensor(0.0, device=pred.device)
            return self._last_loss
        pred = pred[mask]
        target = target[mask]

        if self.mode == "binary":
            if self.class_weights is not None:
                # Apply custom weights for binary classification
                loss = self.bce(pred, target)
                # class_weights[0] for negative class (target=0), class_weights[1] for positive class (target=1)
                weights = (
                    target * self.class_weights[1]
                    + (1 - target) * self.class_weights[0]
                )
                weights = weights.to(pred.device)
                loss = (loss * weights).mean()
            else:
                loss = self.bce(pred, target)
        elif self.mode == "classification":
            loss = self.ce(pred, target.to(dtype=torch.long))
        else:
            raise ValueError(f"Invalid mode: {self.mode}")
        self._last_loss = loss
        return loss


class SARiskLoss(Loss):
    """
    Loss for SA risk prediction.
    Implementation of the risk loss function in the paper:
    Positive-Unlabeled Learning with Non-Negative Risk Estimator
    Using risk loss function to train the model with positive-unlabeled data.
    """

    def __init__(self, beta=0, pi_p=0.05):
        """
        Args:
            beta (float): Beta parameter for clamper
            pi_p (float): Prior probability of positive class
        """
        super().__init__("sa_risk")
        self.beta = beta
        self.pi_p = pi_p
        self.sigmoid = nn.Sigmoid()

    def __call__(self, pred, target):
        mask = target != -1
        if not mask.any():
            return torch.tensor(0.0, device=pred.device)
        pred = pred[mask]
        target = target[mask]

        pred = torch.clamp(pred, min=1e-7, max=1 - 1e-7)
        pred = pred.log() - (1 - pred).log()
        pos_pred = pred[target == 1]
        unlabeled_pred = pred[target == 0]
        target = 2 * target - 1

        risk_pos2pos = self.sigmoid(-pos_pred).mean()
        risk_unlabeled = self.sigmoid(unlabeled_pred).mean()
        if torch.isnan(risk_pos2pos):
            risk_pos2pos = 0.5
        risk_pos2neg = (
            1 - risk_pos2pos
        )  # using positive sample to estimate the risk of unlabeled sample
        if torch.isnan(risk_unlabeled):
            risk_unlabeled = 0.5
        risk_pos2pos = risk_pos2pos * self.pi_p
        risk_pos2neg = risk_pos2neg * self.pi_p
        loss = risk_pos2pos + torch.clamp(
            risk_unlabeled - risk_pos2neg, min=self.beta
        )  # correction term for positive sample in unlabeled set
        assert not torch.isnan(
            loss
        ), f"pos_pred: {pos_pred}, unlabeled_pred: {unlabeled_pred}, risk_pos2pos: {risk_pos2pos}, risk_pos2neg: {risk_pos2neg}, risk_unlabeled: {risk_unlabeled}"
        return loss


class KcatKmLoss(Loss):
    def __init__(
        self, log_transform=True, mode="regression", threshold=0.467, class_weights=None
    ):
        """
        Args:
            log_transform (bool): Whether to apply log transform for regression mode
            mode (str): Either "regression" or "binary"
            threshold (float): Threshold for binary classification (values above are positive)
            class_weights (list): Weights for classes [neg_weight, pos_weight] for binary mode
        """
        super().__init__("kcat_km")
        self.mse = nn.MSELoss(reduction="mean")
        self.log_transform = log_transform
        self.mode = mode
        self.threshold = threshold
        self.class_weights = class_weights

        if class_weights is not None and mode == "binary":
            self.bce = nn.BCELoss(reduction="none")
        else:
            self.bce = nn.BCELoss(reduction="mean")

    def __call__(self, pred, target):
        # Filter out invalid values (-1)
        mask = target != -1
        if not mask.any():
            self._last_loss = torch.tensor(0.0, device=pred.device)
            return self._last_loss

        pred = pred[mask]
        target = target[mask]

        if self.mode == "regression":
            if self.log_transform:
                # Add small constant to avoid log(0)
                target = torch.log(target + 1e-8)
            loss = self.mse(pred, target)
        else:  # binary mode
            # Convert target to binary based on threshold
            binary_target = (target > self.threshold).float()
            if self.class_weights is not None:
                # Apply custom weights for binary classification
                loss = self.bce(pred, binary_target)
                # class_weights[0] for negative class, class_weights[1] for positive class
                weights = (
                    binary_target * self.class_weights[1]
                    + (1 - binary_target) * self.class_weights[0]
                )
                weights = weights.to(pred.device)
                loss = (loss * weights).mean()
            else:
                loss = self.bce(pred, binary_target)

        self._last_loss = loss
        return loss


class SequenceReconstructionLoss(Loss):
    def __init__(self):
        super().__init__("reconstruction")
        self.ce = nn.CrossEntropyLoss(reduction="mean")

    def __call__(self, pred, target):
        mask = target != 0
        pred = pred.reshape(-1, pred.shape[-1])
        mask = mask.reshape(-1)
        target = target.reshape(-1)
        pred = pred[mask]
        target = target[mask].to(dtype=torch.long)
        return self.ce(pred, target)
