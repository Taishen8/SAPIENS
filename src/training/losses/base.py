from abc import ABC, abstractmethod
import torch
import torch.nn as nn
import numpy as np

class Loss(ABC):
    def __init__(self, name):
        self.name = name
        self._last_loss = None
        
    @abstractmethod
    def __call__(self, pred, target):
        """Calculate the loss value"""
        pass
    
    @property
    def last_loss(self):
        """Return the last calculated loss value"""
        return self._last_loss

class WeightedLoss(Loss):
    def __init__(self, losses, weights=None):
        """
        Args:
            losses (list): List of Loss objects
            weights (list): List of weights for each loss. If None, equal weights are used.
        """
        super().__init__("weighted")
        self.losses = losses
        if weights is None:
            weights = [1.0] * len(losses)
        self.weights = torch.tensor(weights)
        
    def __call__(self, preds, targets):
        total_loss = 0
        individual_losses = []
        
        for loss, weight, pred, target in zip(self.losses, self.weights, preds, targets):
            current_loss = loss(pred, target)
            individual_losses.append(current_loss)
            total_loss += weight * current_loss
            
        self._last_loss = total_loss
        return total_loss, individual_losses

class ParetoLoss(Loss):
    def __init__(self, losses, max_iterations=100, tolerance=1e-4):
        """Implementation of Pareto Multi-Task Learning using Frank-Wolfe solver
        Reference: Multi-Task Learning as Multi-Objective Optimization
        Args:
            losses (list): List of Loss objects
            max_iterations (int): Maximum number of Frank-Wolfe iterations
            tolerance (float): Tolerance for early stopping
        """
        super().__init__("pareto")
        self.losses = losses
        self.num_tasks = len(losses)
        self.max_iterations = int(max_iterations)  # Ensure int
        self.tolerance = float(tolerance)  # Ensure float
        
        # Initialize weights uniformly
        self.weights = torch.ones(self.num_tasks) / self.num_tasks
        
    def compute_gradient_matrix(self, backbone_params, task_losses):
        """Compute the gradient inner product matrix M
        M[i,j] = ∇L_i · ∇L_j where ∇L_i is the gradient of task i with respect to backbone parameters
        
        Args:
            backbone_params: Iterator of backbone parameters
            task_losses: List of individual task losses
        """
        # Get gradients for each task
        grads = []
        for loss in task_losses:
            # Compute gradients for this task
            grad = torch.autograd.grad(loss, backbone_params, retain_graph=True)
            # Flatten and concatenate all parameter gradients
            grad_flat = torch.cat([g.flatten() for g in grad])
            grads.append(grad_flat)
        
        # Compute gradient inner product matrix
        M = torch.zeros((self.num_tasks, self.num_tasks))
        for i in range(self.num_tasks):
            for j in range(self.num_tasks):
                M[i,j] = torch.sum(grads[i] * grads[j])
        return M
        
    def find_minimum_norm_point(self, M, alpha, t):
        """Implementation of Algorithm 1 from the paper, returns weight for task t"""
        theta = M @ alpha
        theta_t = M[t]
        
        # Case 1: θᵀθ̄ ≥ θ̄ᵀθ̄
        if torch.dot(theta, theta_t) >= torch.dot(theta_t, theta_t):
            return 1.0
            
        # Case 2: θᵀθ̄ ≥ θᵀθ
        if torch.dot(theta, theta_t) >= torch.dot(theta, theta):
            return 0.0
            
        # Case 3: Compute the minimum norm point
        diff = theta_t - theta
        gamma = torch.dot(diff, theta_t) / torch.dot(diff, diff)
        gamma = torch.clamp(gamma, 0.0, 1.0)
        return gamma
        
    def frank_wolfe_solver(self, M):
        """Implementation of Frank-Wolfe solver (Algorithm 2)"""
        # Initialize α uniformly
        alpha = torch.ones(self.num_tasks) / self.num_tasks
        
        for _ in range(self.max_iterations):
            # Find task with minimum inner product
            t = torch.argmin(torch.sum(M * alpha.unsqueeze(1), dim=0))
            
            # Find the optimal step size using Algorithm 1
            gamma = self.find_minimum_norm_point(M, alpha, t)
            
            # Update α
            new_alpha = (1 - gamma) * alpha
            new_alpha[t] += gamma
            
            # Check convergence
            if abs(gamma) < self.tolerance:
                break
                
            alpha = new_alpha
            
        return alpha
        
    def __call__(self, preds, targets, backbone_params):
        """Compute Pareto loss and update task weights
        
        Args:
            preds: Dictionary of task predictions
            targets: Dictionary of task targets
            backbone_params: Iterator of backbone parameters (shared parameters)
        """
        individual_losses = []
        
        # Compute individual task losses
        for loss_fn, (task_pred, task_target) in zip(self.losses, zip(preds, targets)):
            current_loss = loss_fn(task_pred, task_target)
            individual_losses.append(current_loss)

        backbone_params = [p for p in backbone_params if p.requires_grad]
        
        # Compute gradient matrix using backbone parameters
        M = self.compute_gradient_matrix(backbone_params, individual_losses)
        
        # Update weights using Frank-Wolfe solver
        self.weights = self.frank_wolfe_solver(M)
        
        # Compute weighted sum of losses
        total_loss = sum(w * l for w, l in zip(self.weights, individual_losses))
        self._last_loss = total_loss
        
        return total_loss, individual_losses 