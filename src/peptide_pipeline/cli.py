from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from peptide_pipeline import __version__
from peptide_pipeline.io.manifest import Manifest, ManifestWriter
from peptide_pipeline.aggregate_votes.schemas import DEFAULT_VOTING_THRESHOLD
from peptide_pipeline.aggregate_votes.voting import run_voting_pipeline
from peptide_pipeline.create_spy_dataset.stage1 import make_stage1, make_stage1_naive
from peptide_pipeline.train_classifier.trainer import train_stage1_model
from peptide_pipeline.train_classifier.inferencer import infer_stage1_model
from peptide_pipeline.generate_prompts.generator import generate_prompts
from peptide_pipeline.llm_inference.validator import validate_llm_results
from peptide_pipeline.filter_likely_positive.filter import (
    run_filter_pipeline,
    DEFAULT_CUTOFF,
)
from peptide_pipeline.multi_task_train.mtl_trainer import train_mtl_model
from peptide_pipeline.screen_peptides.screener import screen_peptides


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Directory for run artifacts (inputs/outputs/manifests)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )


def cmd_extract_papers(args: argparse.Namespace) -> int:
    print(f"[extract-papers] PDF to markdown extraction (manual step)")
    print(f"  run-dir: {args.run_dir}")
    print(f"  seed: {args.seed}")
    print()
    print("This is a MANUAL step. Use marker or similar tools:")
    print("  marker_single <pdf_file> <output_dir>")
    print("  marker <pdf_dir> <output_dir>")
    print()
    print("Expected output: One markdown file per PDF in output_dir.")
    return 0


def cmd_generate_prompts(args: argparse.Namespace) -> int:
    print(f"[generate-prompts] Markdown to JSONL prompts")
    print(f"  run-dir: {args.run_dir}")
    print(f"  markdown-dir: {args.markdown_dir}")
    print(f"  model: {args.model}")
    print(f"  seed: {args.seed}")

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    markdown_dir = Path(args.markdown_dir)
    if not markdown_dir.exists():
        print(f"ERROR: Markdown directory not found: {markdown_dir}", file=sys.stderr)
        return 1

    output_path = run_dir / "prompts.jsonl"

    try:
        result_path = generate_prompts(
            markdown_dir=markdown_dir,
            output_path=output_path,
            model=args.model,
        )
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    manifest = Manifest.create(
        stage="generate-prompts",
        seed=args.seed,
        config={"model": args.model},
    )
    manifest.add_input(markdown_dir)
    manifest.add_output(result_path)

    writer = ManifestWriter(run_dir)
    manifest_path = writer.write(manifest, "manifest_generate_prompts.json")

    print(f"  output: {result_path}")
    print(f"  manifest: {manifest_path}")
    return 0


def cmd_validate_llm_results(args: argparse.Namespace) -> int:
    print(f"[validate-llm-results] Validate LLM batch inference results")
    print(f"  run-dir: {args.run_dir}")
    print(f"  results: {args.results}")
    print(f"  seed: {args.seed}")

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"ERROR: Results file not found: {results_path}", file=sys.stderr)
        return 1

    report_path = run_dir / "validation_report.json"

    try:
        report = validate_llm_results(
            results_path=results_path,
            output_path=report_path,
        )
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    manifest = Manifest.create(
        stage="validate-llm-results",
        seed=args.seed,
        config={},
    )
    manifest.add_input(results_path)
    manifest.add_output(report_path)

    writer = ManifestWriter(run_dir)
    manifest_path = writer.write(manifest, "manifest_validate_llm_results.json")

    print(f"  valid: {report['valid_count']}")
    print(f"  errors: {report['error_count']}")
    print(f"  empty: {report['empty_count']}")
    print(f"  total: {report['total']}")
    print(f"  report: {report_path}")
    print(f"  manifest: {manifest_path}")
    return 0


def cmd_aggregate_votes(args: argparse.Namespace) -> int:
    print(f"[aggregate-votes] Majority voting from LLM results")
    print(f"  run-dir: {args.run_dir}")
    print(f"  input: {args.input}")
    print(f"  voting-thresh: {args.voting_thresh}")
    print(f"  seed: {args.seed}")

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    input_files = [Path(f) for f in args.input]
    for f in input_files:
        if not f.exists():
            print(f"ERROR: Input file not found: {f}", file=sys.stderr)
            return 1

    voted_df, dataset_df = run_voting_pipeline(
        input_files=list(input_files),
        voting_thresh=args.voting_thresh,
        remove_thinking=True,
    )

    voted_path = run_dir / "voted.csv"
    dataset_path = run_dir / "aggregated_dataset.csv"
    summary_path = run_dir / "summary.json"

    voted_df.write_csv(voted_path)
    dataset_df.write_csv(dataset_path)

    summary = {
        "stage": "aggregate-votes",
        "voting_threshold": args.voting_thresh,
        "input_files": [str(f) for f in input_files],
        "voted_count": len(voted_df),
        "dataset_count": len(dataset_df),
        "unique_sequences": dataset_df["seq"].n_unique() if len(dataset_df) > 0 else 0,
    }
    summary_path.write_text(json.dumps(summary, indent=2))

    manifest = Manifest.create(
        stage="aggregate-votes",
        seed=args.seed,
        config={"voting_thresh": args.voting_thresh},
    )
    for f in input_files:
        manifest.add_input(f)
    manifest.add_output(voted_path)
    manifest.add_output(dataset_path)
    manifest.add_output(summary_path)

    writer = ManifestWriter(run_dir)
    manifest_path = writer.write(manifest, "manifest_aggregate_votes.json")

    print(f"  voted.csv: {len(voted_df)} rows")
    print(f"  aggregated_dataset.csv: {len(dataset_df)} rows")
    print(f"  manifest: {manifest_path}")
    return 0


def cmd_create_spy_dataset(args: argparse.Namespace) -> int:
    print(f"[create-spy-dataset] PU learning spy dataset creation")
    print(f"  run-dir: {args.run_dir}")
    print(f"  labeled-path: {args.labeled_path}")
    print(f"  unlabeled-path: {args.unlabeled_path}")
    print(f"  spy-ratio: {args.spy_ratio}")
    print(f"  neg-pos-ratio: {args.neg_pos_ratio}")
    print(f"  seed: {args.seed}")
    print(f"  naive: {args.naive}")

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    labeled_path = Path(args.labeled_path)
    unlabeled_path = Path(args.unlabeled_path)

    if not labeled_path.exists():
        print(f"ERROR: Labeled file not found: {labeled_path}", file=sys.stderr)
        return 1
    if not unlabeled_path.exists():
        print(f"ERROR: Unlabeled file not found: {unlabeled_path}", file=sys.stderr)
        return 1

    output_path = run_dir / "spy_dataset.csv"

    try:
        if args.naive:
            result_path = make_stage1_naive(
                labeled_path=labeled_path,
                unlabeled_path=unlabeled_path,
                output_path=output_path,
                seed=args.seed,
                spy_ratio=args.spy_ratio,
                neg_pos_ratio=args.neg_pos_ratio,
            )
        else:
            result_path = make_stage1(
                labeled_path=labeled_path,
                unlabeled_path=unlabeled_path,
                output_path=output_path,
                seed=args.seed,
                spy_ratio=args.spy_ratio,
                neg_pos_ratio=args.neg_pos_ratio,
            )
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    report_path = run_dir / "spy_dataset_report.json"
    report_data = json.loads(report_path.read_text()) if report_path.exists() else {}

    manifest = Manifest.create(
        stage="create-spy-dataset",
        seed=args.seed,
        config={
            "spy_ratio": args.spy_ratio,
            "neg_pos_ratio": args.neg_pos_ratio,
            "naive": args.naive,
        },
    )
    manifest.add_input(labeled_path)
    manifest.add_input(unlabeled_path)
    manifest.add_output(result_path)
    manifest.add_output(report_path)

    writer = ManifestWriter(run_dir)
    manifest_path = writer.write(manifest, "manifest_create_spy_dataset.json")

    print(f"  output: {result_path}")
    print(f"  report: {report_path}")
    if report_data:
        counts = report_data.get("counts", {})
        print(f"  counts: positive={counts.get('positive', 0)}, spy={counts.get('spy', 0)}, "
              f"negative={counts.get('negative', 0)}, unlabeled={counts.get('unlabeled', 0)}, "
              f"total={counts.get('total', 0)}")
    print(f"  manifest: {manifest_path}")
    return 0


def cmd_train_classifier(args: argparse.Namespace) -> int:
    print(f"[train-classifier] Train classifier on spy dataset")
    print(f"  run-dir: {args.run_dir}")
    print(f"  config: {args.config}")
    print(f"  data: {args.data}")
    print(f"  fold: {args.fold}")
    print(f"  seed: {args.seed}")

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    config_path = Path(args.config)
    data_path = Path(args.data)

    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}", file=sys.stderr)
        return 1
    if not data_path.exists():
        print(f"ERROR: Data file not found: {data_path}", file=sys.stderr)
        return 1

    try:
        best_model_path = train_stage1_model(
            config_path=config_path,
            data_path=data_path,
            run_dir=run_dir,
            seed=args.seed,
            fold=args.fold,
        )
    except Exception as e:
        print(f"ERROR: Training failed: {e}", file=sys.stderr)
        return 1

    manifest = Manifest.create(
        stage="train-classifier",
        seed=args.seed,
        config={"config_path": str(config_path), "fold": args.fold},
    )
    manifest.add_input(config_path)
    manifest.add_input(data_path)
    manifest.add_output(best_model_path)
    manifest.add_output(run_dir / "train_classifier_report.json")

    writer = ManifestWriter(run_dir)
    manifest_path = writer.write(manifest, "manifest_train_classifier.json")

    print(f"  best_model: {best_model_path}")
    print(f"  manifest: {manifest_path}")
    return 0


def cmd_infer_classifier(args: argparse.Namespace) -> int:
    print(f"[infer-classifier] Inference for spy threshold determination")
    print(f"  run-dir: {args.run_dir}")
    print(f"  data: {args.data}")
    print(f"  model-dir: {args.model_dir}")
    print(f"  seed: {args.seed}")

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path(args.data)
    model_dir = Path(args.model_dir)

    if not data_path.exists():
        print(f"ERROR: Data file not found: {data_path}", file=sys.stderr)
        return 1
    if not model_dir.exists():
        print(f"ERROR: Model directory not found: {model_dir}", file=sys.stderr)
        return 1

    config_path = Path(args.config) if args.config else None
    if config_path and not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}", file=sys.stderr)
        return 1

    try:
        output_path = infer_stage1_model(
            data_path=data_path,
            model_dir=model_dir,
            run_dir=run_dir,
            config_path=config_path,
        )
    except Exception as e:
        print(f"ERROR: Inference failed: {e}", file=sys.stderr)
        return 1

    manifest = Manifest.create(
        stage="infer-classifier",
        seed=args.seed,
        config={"model_dir": str(model_dir)},
    )
    manifest.add_input(data_path)
    manifest.add_output(output_path)
    manifest.add_output(run_dir / "infer_classifier_report.json")

    writer = ManifestWriter(run_dir)
    manifest_path = writer.write(manifest, "manifest_infer_classifier.json")

    print(f"  predictions: {output_path}")
    print(f"  manifest: {manifest_path}")
    return 0


def cmd_filter_likely_pos(args: argparse.Namespace) -> int:
    print(f"[filter-likely-pos] Filter likely positives using spy threshold")
    print(f"  run-dir: {args.run_dir}")
    print(f"  stage1-data: {args.stage1_data}")
    print(f"  predictions: {args.predictions}")
    print(f"  cutoff: {args.cutoff}")
    print(f"  seed: {args.seed}")

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    stage1_path = Path(args.stage1_data)
    preds_path = Path(args.predictions)

    if not stage1_path.exists():
        print(f"ERROR: Stage1 data file not found: {stage1_path}", file=sys.stderr)
        return 1
    if not preds_path.exists():
        print(f"ERROR: Predictions file not found: {preds_path}", file=sys.stderr)
        return 1

    pred_key = None
    if args.pred_key:
        pred_key = [k.strip() for k in args.pred_key.split(",")]

    try:
        stage2_path, report_path = run_filter_pipeline(
            stage1_path=stage1_path,
            preds_path=preds_path,
            output_dir=run_dir,
            cutoff=args.cutoff,
            pred_key=pred_key,
        )
    except Exception as e:
        print(f"ERROR: Filter pipeline failed: {e}", file=sys.stderr)
        return 1

    report = json.loads(report_path.read_text())

    manifest = Manifest.create(
        stage="filter-likely-pos",
        seed=args.seed,
        config={
            "cutoff": args.cutoff,
            "pred_key": pred_key or ["model_0_sa"],
        },
    )
    manifest.add_input(stage1_path)
    manifest.add_input(preds_path)
    manifest.add_output(stage2_path)
    manifest.add_output(report_path)

    writer = ManifestWriter(run_dir)
    manifest_path = writer.write(manifest, "manifest_filter_likely_pos.json")

    counts = report.get("counts", {})
    stats = report.get("spy_stats", {})
    print(f"  threshold: {report.get('threshold', 'N/A'):.4f}")
    print(f"  spy_count: {stats.get('spy_count', 0)}")
    print(f"  positives: {counts.get('positives', 0)}")
    print(f"  inferred_positives: {counts.get('inferred_positives', 0)}")
    print(f"  negatives: {counts.get('negatives', 0)}")
    print(f"  total: {counts.get('total', 0)}")
    print(f"  stage2_dataset: {stage2_path}")
    print(f"  report: {report_path}")
    print(f"  manifest: {manifest_path}")
    return 0


def cmd_train_mtl(args: argparse.Namespace) -> int:
    print(f"[train-mtl] Multi-task learning training")
    print(f"  run-dir: {args.run_dir}")
    print(f"  config: {args.config}")
    print(f"  data: {args.data}")
    print(f"  fold: {args.fold}")
    print(f"  seed: {args.seed}")

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    config_path = Path(args.config)
    data_path = Path(args.data)

    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}", file=sys.stderr)
        return 1
    if not data_path.exists():
        print(f"ERROR: Data file not found: {data_path}", file=sys.stderr)
        return 1

    try:
        best_model_path = train_mtl_model(
            config_path=config_path,
            data_path=data_path,
            run_dir=run_dir,
            seed=args.seed,
            fold=args.fold,
        )
    except Exception as e:
        print(f"ERROR: MTL training failed: {e}", file=sys.stderr)
        return 1

    manifest = Manifest.create(
        stage="train-mtl",
        seed=args.seed,
        config={"config_path": str(config_path), "fold": args.fold},
    )
    manifest.add_input(config_path)
    manifest.add_input(data_path)
    manifest.add_output(best_model_path)
    manifest.add_output(run_dir / "train_mtl_report.json")

    writer = ManifestWriter(run_dir)
    manifest_path = writer.write(manifest, "manifest_train_mtl.json")

    print(f"  best_model: {best_model_path}")
    print(f"  manifest: {manifest_path}")
    return 0


def cmd_screen_peptides(args: argparse.Namespace) -> int:
    print(f"[screen-peptides] Screen peptides using trained MTL model")
    print(f"  run-dir: {args.run_dir}")
    print(f"  input: {args.input}")
    print(f"  model-dir: {args.model_dir}")
    print(f"  config: {args.config}")
    print(f"  chunk-size: {args.chunk_size}")
    print(f"  batch-size: {args.batch_size}")
    print(f"  seed: {args.seed}")

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    input_path = Path(args.input)
    model_dir = Path(args.model_dir)

    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}", file=sys.stderr)
        return 1
    if not model_dir.exists():
        print(f"ERROR: Model directory not found: {model_dir}", file=sys.stderr)
        return 1

    config_path = Path(args.config) if args.config else None
    if config_path and not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}", file=sys.stderr)
        return 1

    try:
        output_path = screen_peptides(
            data_path=input_path,
            model_dir=model_dir,
            run_dir=run_dir,
            config_path=config_path,
            chunk_size=args.chunk_size,
            batch_size=args.batch_size,
        )
    except Exception as e:
        print(f"ERROR: Screening failed: {e}", file=sys.stderr)
        return 1

    manifest = Manifest.create(
        stage="screen-peptides",
        seed=args.seed,
        config={
            "model_dir": str(model_dir),
            "chunk_size": args.chunk_size,
            "batch_size": args.batch_size,
        },
    )
    manifest.add_input(input_path)
    # Note: model_dir is a directory, not added to manifest
    manifest.add_output(output_path)
    manifest.add_output(run_dir / "screen_peptides_report.json")

    writer = ManifestWriter(run_dir)
    manifest_path = writer.write(manifest, "manifest_screen_peptides.json")

    print(f"  predictions: {output_path}")
    print(f"  manifest: {manifest_path}")
    return 0


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="peptide_pipeline",
        description="Reproducible ML pipeline for peptide self-assembly prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Pipeline stages:
  extract-papers       Stage 1: PDF to markdown extraction (manual)
  generate-prompts     Stage 2: Markdown to JSONL prompts
  validate-llm-results Stage 3: Validate LLM batch inference results
  aggregate-votes      Stage 4: Majority voting from LLM results
  create-spy-dataset   Stage 5: Create PU learning spy dataset
  train-classifier     Stage 6: Train classifier on spy dataset
  infer-classifier     Stage 6: Inference for spy threshold
  filter-likely-pos    Stage 7: Filter likely positives using spy threshold
  train-mtl            Stage 8: Multi-task learning training
  screen-peptides      Stage 9: Screen HXH heptapeptides with MTL model

Example:
  peptide_pipeline aggregate-votes --run-dir ./runs/exp001 --seed 42
""",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(
        title="commands",
        dest="command",
        metavar="<command>",
    )

    # extract-papers (Stage 1)
    p_extract = subparsers.add_parser(
        "extract-papers",
        help="PDF to markdown extraction (manual step)",
        description="Document the manual PDF extraction step using marker or similar tools.",
    )
    _add_common_args(p_extract)
    p_extract.set_defaults(func=cmd_extract_papers)

    # generate-prompts (Stage 2)
    p_prompts = subparsers.add_parser(
        "generate-prompts",
        help="Markdown to JSONL prompts",
        description="Generate JSONL prompts for LLM batch API from markdown files.",
    )
    _add_common_args(p_prompts)
    p_prompts.add_argument(
        "--markdown-dir",
        type=Path,
        required=True,
        help="Directory containing markdown files from PDF extraction",
    )
    p_prompts.add_argument(
        "--model",
        type=str,
        default="gpt-4o",
        help="Model name for LLM batch API (default: gpt-4o)",
    )
    p_prompts.set_defaults(func=cmd_generate_prompts)

    # validate-llm-results (Stage 3)
    p_validate = subparsers.add_parser(
        "validate-llm-results",
        help="Validate LLM batch inference results",
        description="Validate JSONL results from LLM batch API before aggregation.",
    )
    _add_common_args(p_validate)
    p_validate.add_argument(
        "--results",
        type=Path,
        required=True,
        help="JSONL file from LLM batch API response",
    )
    p_validate.set_defaults(func=cmd_validate_llm_results)

    # aggregate-votes (Stage 4)
    p_agg = subparsers.add_parser(
        "aggregate-votes",
        help="Majority voting from LLM results",
        description="Aggregate LLM predictions using majority voting to create labeled dataset.",
    )
    _add_common_args(p_agg)
    p_agg.add_argument(
        "--input",
        type=str,
        nargs="+",
        required=True,
        help="JSONL file(s) from LLM batch API responses",
    )
    p_agg.add_argument(
        "--voting-thresh",
        type=int,
        default=DEFAULT_VOTING_THRESHOLD,
        help=f"Minimum vote count to keep a sequence (default: {DEFAULT_VOTING_THRESHOLD})",
    )
    p_agg.add_argument(
        "--ground-truth",
        type=Path,
        default=None,
        help="Optional ground truth CSV for comparison (not used in voting)",
    )
    p_agg.set_defaults(func=cmd_aggregate_votes)

    # create-spy-dataset (Stage 5)
    p_spy = subparsers.add_parser(
        "create-spy-dataset",
        help="Create PU learning spy dataset",
        description="Create dataset for PU learning with spy samples for threshold calibration.",
    )
    _add_common_args(p_spy)
    p_spy.add_argument(
        "--labeled-path",
        type=Path,
        required=True,
        help="Path to labeled dataset CSV (with sa column)",
    )
    p_spy.add_argument(
        "--unlabeled-path",
        type=Path,
        required=True,
        help="Path to unlabeled dataset CSV",
    )
    p_spy.add_argument(
        "--spy-ratio",
        type=float,
        default=0.1,
        help="Fraction of positive samples to use as spies (default: 0.1)",
    )
    p_spy.add_argument(
        "--neg-pos-ratio",
        type=float,
        default=10.0,
        help="Target ratio of negative to positive samples (default: 10.0)",
    )
    p_spy.add_argument(
        "--naive",
        action="store_true",
        help="Use naive method (no length stratification)",
    )
    p_spy.set_defaults(func=cmd_create_spy_dataset)

    # train-classifier (Stage 6)
    p_train = subparsers.add_parser(
        "train-classifier",
        help="Train classifier on spy dataset",
        description="Train model on PU learning spy dataset.",
    )
    _add_common_args(p_train)
    p_train.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML training config file",
    )
    p_train.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Path to spy dataset CSV",
    )
    p_train.add_argument(
        "--fold",
        type=int,
        default=0,
        help="Fold index to train (default: 0)",
    )
    p_train.set_defaults(func=cmd_train_classifier)

    # infer-classifier (Stage 6 inference)
    p_infer_cls = subparsers.add_parser(
        "infer-classifier",
        help="Inference for spy threshold determination",
        description="Run inference on trained classifier to determine spy threshold.",
    )
    _add_common_args(p_infer_cls)
    p_infer_cls.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Path to spy dataset CSV for inference",
    )
    p_infer_cls.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory containing trained model files (.gz)",
    )
    p_infer_cls.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to YAML config (uses defaults if not provided)",
    )
    p_infer_cls.set_defaults(func=cmd_infer_classifier)

    # filter-likely-pos (Stage 7) - renamed from pu-stage2
    p_filter = subparsers.add_parser(
        "filter-likely-pos",
        help="Filter likely positives using spy threshold",
        description="Create filtered dataset using spy threshold from classifier inference.",
    )
    _add_common_args(p_filter)
    p_filter.add_argument(
        "--stage1-data",
        type=Path,
        required=True,
        help="Path to stage1 spy dataset CSV",
    )
    p_filter.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Path to predictions CSV from infer-classifier",
    )
    p_filter.add_argument(
        "--cutoff",
        type=float,
        default=DEFAULT_CUTOFF,
        help=f"Percentile cutoff for spy threshold (default: {DEFAULT_CUTOFF})",
    )
    p_filter.add_argument(
        "--pred-key",
        type=str,
        default=None,
        help="Comma-separated prediction column names (default: model_0_sa)",
    )
    p_filter.set_defaults(func=cmd_filter_likely_pos)

    # train-mtl (Stage 8)
    p_mtl = subparsers.add_parser(
        "train-mtl",
        help="Multi-task learning training",
        description="Train multi-task learning model on stage2 dataset with 3 tasks: sa, kcat/Km, reconstruction.",
    )
    _add_common_args(p_mtl)
    p_mtl.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML MTL training config file",
    )
    p_mtl.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Path to stage2 dataset CSV",
    )
    p_mtl.add_argument(
        "--fold",
        type=int,
        default=0,
        help="Fold index to train (default: 0)",
    )
    p_mtl.set_defaults(func=cmd_train_mtl)

    # screen-peptides (Stage 9) - renamed from infer
    p_screen = subparsers.add_parser(
        "screen-peptides",
        help="Screen peptides using trained MTL model",
        description="Run final inference to screen HXH heptapeptides using trained MTL model.",
    )
    _add_common_args(p_screen)
    p_screen.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to CSV file with sequences to screen (must have 'seq' column)",
    )
    p_screen.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory containing trained MTL model files (.gz)",
    )
    p_screen.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to YAML config (uses defaults if not provided)",
    )
    p_screen.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Optional chunk size for processing large datasets (e.g., 100000)",
    )
    p_screen.add_argument(
        "--batch-size",
        type=int,
        default=1024,
        help="Batch size for inference (default: 1024)",
    )
    p_screen.set_defaults(func=cmd_screen_peptides)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
