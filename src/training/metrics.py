import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    ndcg_score,
    r2_score,
    roc_auc_score,
)


def roc_auc_pos(truth, pred, threshold=None):
    truth = torch.tensor(truth).squeeze()
    pred = torch.tensor(pred).squeeze()

    mask = truth != -1
    if not mask.any():
        return 0.0

    truth = truth[mask]
    pred = pred[mask]

    if threshold is not None:
        truth = truth > threshold

    if len(pred.shape) > 1:
        assert pred.shape[1] == 2, "pred must have 2 classes"
        pred = pred[:, 1]
    return roc_auc_score(truth, pred)


def pu_err(truth, pred, threshold=0.5):
    # Estimation of error rate using prediction of PU learning, it's error rate plus p(y=1)
    truth = torch.tensor(truth).squeeze()
    pred = torch.tensor(pred).squeeze()

    mask = truth != -1
    if not mask.any():
        return -1.0
    truth = truth[mask]
    pred = pred[mask]

    p_1 = pred.mean()  # Frequency of positive prediction
    p_0 = 1 - p_1  # Frequency of negative prediction
    p_err_0 = truth[pred < threshold].mean()  # Error rate of negative prediction
    return p_1 + 2 * p_err_0 * p_0


def pr_auc_pos(truth, pred, threshold=0.5):
    truth = torch.tensor(truth).squeeze()
    pred = torch.tensor(pred).squeeze()
    mask = truth != -1
    if not mask.any():
        return 0.0
    truth = truth[mask]
    pred = pred[mask]
    if threshold is not None:
        truth = truth > threshold
    if len(pred.shape) > 1:
        assert pred.shape[1] == 2, "pred must have 2 classes"
        pred = pred[:, 1]
    return average_precision_score(truth, pred)


def f1_pos(truth, pred, threshold=0.5):
    truth = torch.tensor(truth).squeeze()
    pred = torch.tensor(pred).squeeze()
    mask = truth != -1
    if not mask.any():
        return 0.0
    truth = truth[mask]
    pred = pred[mask]
    return f1_score(truth, pred > threshold)


def gmean_pos(truth, pred, threshold=0.5):
    truth = torch.tensor(truth).squeeze()
    pred = torch.tensor(pred).squeeze()
    mask = truth != -1
    if not mask.any():
        return 0.0
    truth = truth[mask]
    pred = pred[mask]
    tp, fp, fn, tn = confusion_matrix(truth, pred > threshold).ravel()
    return np.sqrt(tp * tn / (tp + fn) / (tn + fp))


def accuracy_pos(truth, pred, threshold=0.5):
    truth = torch.tensor(truth).squeeze()
    pred = torch.tensor(pred).squeeze()
    mask = truth != -1
    if not mask.any():
        return 0.0
    truth = truth[mask]
    pred = pred[mask]
    tp, fp, fn, tn = confusion_matrix(truth, pred > threshold).ravel()
    return (tp + tn) / (tp + fp + fn + tn)


def r2_pos(truth, pred):
    truth = torch.tensor(truth).squeeze()
    pred = torch.tensor(pred).squeeze()
    mask = truth != -1
    if not mask.any():
        return -1.0
    truth = (truth[mask] + 1e-8).log()
    pred = pred[mask]
    return r2_score(truth, pred)


def pearson(truth, pred):
    truth = torch.tensor(truth).squeeze()
    pred = torch.tensor(pred).squeeze()
    mask = truth != -1
    if not mask.any():
        return -1.0
    truth = np.log(truth[mask] + 1e-8).tolist()
    pred = pred[mask].tolist()

    return pearsonr(truth, pred).statistic

def spearman(truth, pred):
    truth = torch.tensor(truth).squeeze()
    pred = torch.tensor(pred).squeeze()
    mask = truth != -1
    if not mask.any():
        return -1.0
    truth = np.log(truth[mask] + 1e-8).tolist()
    pred = pred[mask].tolist()
    return spearmanr(truth, pred).statistic

def ndcg(truth, pred):
    truth = torch.tensor(truth).squeeze()
    pred = torch.tensor(pred).squeeze()
    mask = truth != -1
    if not mask.any():
        return -1.0
    truth = truth[mask].tolist()
    pred = pred[mask].tolist()
    return ndcg_score([truth], [pred], k=int(0.2 * len(truth)))


def get_kcat_km_metrics(mode="regression", threshold=0.467):
    """Get appropriate metrics based on Kcat/Km prediction mode"""
    if mode == "regression":
        return {"r2": r2_pos, "ndcg": ndcg, "pearson": pearson, "spearman": spearman}
    else:  # binary mode
        return {"auc": lambda truth, pred: roc_auc_pos(truth, pred, threshold), "ndcg": ndcg, "pearson": pearson, "spearman": spearman}


