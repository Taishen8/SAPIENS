# Task Selection Guide

The training system now supports flexible task selection. You can choose which tasks to train by specifying a `tasks` list in your config file.

## Available Tasks

- `sa`: Self-Assembly task (binary classification)
- `kcat/Km`: Kcat/Km prediction task (regression or binary)
- `reconstruction`: Sequence reconstruction task

## Configuration

### In YAML Config

Add a `tasks` list under `training:` section:

```yaml
training:
  mode: "pareto"  # or "joint" or "single_task"
  tasks: ["kcat/Km", "reconstruction"]  # Only train these two tasks
  # ... other parameters
```

### Examples

#### 1. Kcat + Reconstruction with Pareto
```yaml
training:
  mode: "pareto"
  tasks: ["kcat/Km", "reconstruction"]
  result: "kcat/Km_ndcg"
```

#### 2. All Three Tasks with Pareto
```yaml
training:
  mode: "pareto"
  tasks: ["sa", "kcat/Km", "reconstruction"]
  result: "kcat/Km_ndcg"
```

#### 3. SA + Kcat with Joint Training
```yaml
training:
  mode: "joint"
  tasks: ["sa", "kcat/Km"]
  loss_weights: [1.0, 1.0]  # Must match order of tasks
```

#### 4. Single Task (Kcat only)
```yaml
training:
  mode: "single_task"
  tasks: ["kcat/Km"]
  primary_task: "kcat/Km"
```

### Command Line Override

You can also override tasks via command line:

```bash
python example_single_fold_training_full.py \
  --config config.yaml \
  --tasks kcat/Km reconstruction
```

## Important Notes

1. **Loss Weights**: When using `joint` mode, the `loss_weights` list must match the order of tasks in the `tasks` list. For example:
   - `tasks: ["sa", "kcat/Km"]` → `loss_weights: [1.0, 1.0]`
   - `tasks: ["kcat/Km", "reconstruction"]` → `loss_weights: [1.0, 2.0]`

2. **Pareto Mode**: In pareto mode, loss weights are computed automatically by the Frank-Wolfe solver, so `loss_weights` is ignored.

3. **Backward Compatibility**: If `tasks` is not specified, the system defaults to all three tasks: `["sa", "kcat/Km", "reconstruction"]`. The old `use_reconstruction` flag still works for backward compatibility.

4. **Primary Task**: For `single_task` mode, `primary_task` must be one of the tasks in the `tasks` list.

