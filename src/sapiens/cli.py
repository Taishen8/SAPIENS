"""Unified cross-platform CLI for SAPIENS v2 (`python -m sapiens` or `sapiens`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sapiens.agent_engine import (
    replay_cached_agent_outputs,
    run_openai_compatible_prompt,
    summarize_rule_validation,
)
from sapiens.data_engine import audit_spy_pu_dataset, summarize_benchmark
from sapiens.device import resolve_device
from sapiens.exp_analysis import fit_sample_pnpa_dataset, summarize_spectroscopy
from sapiens.model_engine import evaluate_bundled_models, score_sequences


def _print_json(payload: object) -> None:
    print(json.dumps(payload, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sapiens",
        description="SAPIENS v2: Assembly-informed AI & LLM-assisted rule discovery CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("benchmark", help="Summarize 100-paper LLM benchmark & Spy-PU audit.")
    p_bench.add_argument(
        "--vote-threshold",
        type=int,
        default=9,
        help="Vote cutoff k for sweep metrics (note: bootstrap CIs are precomputed for k=9 only).",
    )

    p_eval = sub.add_parser("evaluate", help="Evaluate bundled checkpoints (train-fold & held-out LORO).")
    p_eval.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:N")

    p_pred = sub.add_parser("predict", help="Score peptide sequences with canonical ensemble.")
    p_pred.add_argument("sequences", nargs="+", help="One or more sequences (e.g. IHVHLYI NHVHFII IHIHIQI)")
    p_pred.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:N")

    p_rep = sub.add_parser("agent-replay", help="Validate & aggregate cached Stage 2/3 agent outputs offline.")
    p_rep.add_argument("--pass-number", type=int, choices=(1, 2), default=1, help="Cached selection pass (1 or 2).")

    p_live = sub.add_parser("agent-run", help="Run a live prompt against an OpenAI-compatible LLM API.")
    p_live.add_argument("--prompt-file", type=Path, required=True, help="Path to a self-contained UTF-8 prompt file.")
    p_live.add_argument("--model", default=None, help="Model name (defaults to SAPIENS_LLM_MODEL or deepseek-reasoner).")
    p_live.add_argument("--base-url", default=None, help="API base URL (defaults to OPENAI_BASE_URL or DeepSeek v1).")

    sub.add_parser("rules", help="Recompute Rule 1 (Group O) and Rule 2 (P7=I H=1) validation stats.")

    p_kin = sub.add_parser("fit-kinetics", help="Run frozen exp_softL1 on bundled sample pNPA traces.")
    p_kin.add_argument(
        "--traces-csv",
        type=Path,
        default=None,
        help="Optional CSV with columns: sample, sequence, is_blank, substrate_mM, time_s, absorbance.",
    )

    sub.add_parser("spectroscopy", help="Summarize curated CD, ATR-FTIR, and XRD statistics.")

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "benchmark":
            _print_json({
                "llm_benchmark": summarize_benchmark(args.vote_threshold),
                "spy_pu_dataset": audit_spy_pu_dataset(),
            })
        elif args.command == "evaluate":
            dev = resolve_device(args.device)
            _print_json(evaluate_bundled_models(device=dev))
        elif args.command == "predict":
            dev = resolve_device(args.device)
            _print_json(score_sequences(args.sequences, device=dev))
        elif args.command == "agent-replay":
            _print_json(replay_cached_agent_outputs(pass_number=args.pass_number))
        elif args.command == "agent-run":
            prompt = args.prompt_file.read_text(encoding="utf-8")
            _print_json(run_openai_compatible_prompt(prompt, model=args.model, base_url=args.base_url))
        elif args.command == "rules":
            _print_json(summarize_rule_validation())
        elif args.command == "fit-kinetics":
            _print_json(fit_sample_pnpa_dataset(traces_csv=args.traces_csv))
        elif args.command == "spectroscopy":
            _print_json(summarize_spectroscopy())
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
