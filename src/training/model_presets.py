MODEL_0 = {
    "hidden_dim_head": 16,
    "hidden_dim_pep": 16,
    "dim_feedforward": 128,
    "num_heads_pep": 10,
    "n_en": 1,
    "n_de": 1,
}

MODEL_1 = {
    "hidden_dim_head": 16,
    "hidden_dim_pep": 16,
    "dim_feedforward": 160,
    "num_heads_pep": 10,
    "n_en": 2,
    "n_de": 2,
}

MODEL_2 = {
    "hidden_dim_head": 512,
    "hidden_dim_pep": 32,
    "num_heads_pep": 16,
    "dim_feedforward": 512,
    "n_en": 2,
    "n_de": 2,
}


_PRESETS = {
    "model_0": MODEL_0,
    "model_1": MODEL_1,
    "model_2": MODEL_2,
}


def get_model_preset(name: str):
    if name not in _PRESETS:
        raise ValueError(f"Unknown model preset: {name}. Available: {sorted(_PRESETS)}")
    return _PRESETS[name].copy()


