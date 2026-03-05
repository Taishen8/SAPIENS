import torch.nn as nn

def simple_MLP(dims, activation=nn.GELU):
    """
    Create a simple MLP with the given dimensions and activation function.
    
    Args:
        dims (list): List of integers specifying the dimensions of each layer
        activation: Activation function to use between layers (default: GELU)
    
    Returns:
        nn.Sequential: The constructed MLP
    """
    layers = []
    for i in range(len(dims)-1):
        layers.append(nn.Linear(dims[i], dims[i+1]))
        if i < len(dims)-2:  # Don't add activation after the last layer
            layers.append(activation())
    return nn.Sequential(*layers) 