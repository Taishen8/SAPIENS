# Training module
# Import submodules lazily to avoid circular imports and allow partial imports

__all__ = [
    "TrainingConfig",
    "ModelConfig", 
    "TrainingMode",
    "DataManager",
    "ModelFactory",
    "TrainingEngine",
    "Trainer",
]

# Lazy imports - only import when accessed
def __getattr__(name):
    if name == "TrainingConfig":
        from .config import TrainingConfig
        return TrainingConfig
    elif name == "ModelConfig":
        from .config import ModelConfig
        return ModelConfig
    elif name == "TrainingMode":
        from .config import TrainingMode
        return TrainingMode
    elif name == "DataManager":
        from .data_manager import DataManager
        return DataManager
    elif name == "ModelFactory":
        from .model_factory import ModelFactory
        return ModelFactory
    elif name == "TrainingEngine":
        from .training_engine import TrainingEngine
        return TrainingEngine
    elif name == "Trainer":
        from .train_tune import Trainer
        return Trainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
