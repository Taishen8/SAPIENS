from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl

from peptide_pipeline.create_spy_dataset.utils import VALID_AMINO_ACIDS, is_valid_seq


def make_stage1_naive(
    labeled_path: str | Path,
    unlabeled_path: str | Path,
    output_path: str | Path | None = None,
    seed: int = 42,
    spy_ratio: float = 0.1,
    neg_pos_ratio: float = 10.0,
    exclude_seqs: Sequence[str] | None = None,
) -> Path:
    if exclude_seqs is None:
        exclude_seqs = []

    labeled_df = pl.read_csv(labeled_path, comment_prefix="#")
    unlabeled_df = pl.read_csv(unlabeled_path, comment_prefix="#")

    pos_df = labeled_df.filter(pl.col("sa") == "YES")
    neg_df = labeled_df.filter(pl.col("sa") == "NO")

    pos_cnt = len(pos_df)
    neg_cnt = len(neg_df)
    spy_cnt = int(pos_cnt * spy_ratio)

    if spy_cnt < 1:
        raise ValueError(
            f"spy_ratio * pos_cnt = {spy_ratio} * {pos_cnt} = {spy_ratio * pos_cnt:.2f} < 1. "
            f"Need at least 1 spy sample. Increase spy_ratio or add more positive samples."
        )

    unlabeled_cnt = int(pos_cnt * neg_pos_ratio) - neg_cnt
    is_spy_list = [True] * spy_cnt + [False] * (pos_cnt - spy_cnt)

    random.seed(seed)
    random.shuffle(is_spy_list)

    np.random.seed(seed)
    if unlabeled_cnt > 0:
        unlabeled_df = unlabeled_df.sample(n=min(unlabeled_cnt, len(unlabeled_df)), seed=seed)
    else:
        unlabeled_df = pl.DataFrame()

    rows = []
    assert len(is_spy_list) == len(pos_df)
    for is_spy, row in zip(is_spy_list, pos_df.rows(named=True)):
        rows.append(
            {
                "seq": row["seq"],
                "sa": "NO" if is_spy else "YES",
                "sa_real": "YES",
                "kcat/Km": row["kcat/Km"],
            }
        )

    for row in neg_df.rows(named=True):
        rows.append({"seq": row["seq"], "sa": "NO", "sa_real": "NO", "kcat/Km": row["kcat/Km"]})

    for row in unlabeled_df.rows(named=True):
        rows.append({"seq": row["seq"], "sa": "NO", "sa_real": "UNLABELED", "kcat/Km": np.nan})

    exclude_set = set(exclude_seqs)
    rows = [row for row in rows if row["seq"] not in exclude_set and is_valid_seq(row["seq"])]

    if output_path is None:
        raise ValueError("output_path is required")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    comment_lines = [
        f"# PU_stage1 dataset made by make_stage1_naive",
        f"# labeled_path: {labeled_path}",
        f"# unlabeled_path: {unlabeled_path}",
        f"# neg_pos_ratio: {neg_pos_ratio}",
        f"# spy_ratio: {spy_ratio}",
        f"# seed: {seed}",
        f"# excluded_seqs: {list(exclude_seqs)}",
    ]
    comment_str = "\n".join(comment_lines)

    csv_str = pl.DataFrame(rows).write_csv()
    with open(output_path, "w") as f:
        f.write(comment_str + "\n" + csv_str)

    report_path = output_path.parent / "spy_dataset_report.json"
    report = {
        "method": "naive",
        "seed": seed,
        "spy_ratio": spy_ratio,
        "neg_pos_ratio": neg_pos_ratio,
        "counts": {
            "positive": pos_cnt - spy_cnt,
            "spy": spy_cnt,
            "negative": neg_cnt,
            "unlabeled": len(unlabeled_df),
            "total": len(rows),
        },
        "labeled_path": str(labeled_path),
        "unlabeled_path": str(unlabeled_path),
        "output_path": str(output_path),
    }
    report_path.write_text(json.dumps(report, indent=2))

    return output_path


def make_stage1(
    labeled_path: str | Path,
    unlabeled_path: str | Path,
    output_path: str | Path | None = None,
    seed: int = 42,
    spy_ratio: float = 0.1,
    neg_pos_ratio: float = 10.0,
    exclude_seqs: Sequence[str] | None = None,
    max_len: int = 30,
) -> Path:
    if exclude_seqs is None:
        exclude_seqs = []

    labeled_df_all = pl.read_csv(labeled_path, comment_prefix="#")
    unlabeled_df_all = pl.read_csv(unlabeled_path, comment_prefix="#")

    dfs = [
        (
            labeled_df_all.filter(pl.col("seq").str.len_chars() == i),
            unlabeled_df_all.filter(pl.col("seq").str.len_chars() == i),
        )
        for i in range(max_len + 1)
    ]

    random.seed(seed)
    rows = []
    total_spy_cnt = 0
    total_pos_cnt = 0
    total_neg_cnt = 0
    total_unlabeled_cnt = 0

    for curr_len, (labeled_df, unlabeled_df) in enumerate(dfs):
        pos_df = labeled_df.filter(pl.col("sa") == "YES")
        neg_df = labeled_df.filter(pl.col("sa") == "NO")

        pos_cnt = len(pos_df)
        neg_cnt = len(neg_df)
        spy_cnt = int(pos_cnt * spy_ratio)

        if pos_cnt > 0 and spy_cnt < 1 and spy_ratio > 0:
            raise ValueError(
                f"At length {curr_len}: spy_ratio * pos_cnt = {spy_ratio} * {pos_cnt} = {spy_ratio * pos_cnt:.2f} < 1. "
                f"Need at least 1 spy sample per length with positive samples. "
                f"Increase spy_ratio or add more positive samples."
            )

        unlabeled_cnt = int(
            min(pos_cnt * neg_pos_ratio - neg_cnt, 20**curr_len - len(labeled_df))
        )
        if unlabeled_cnt < 0:
            unlabeled_cnt = 0

        is_spy_list = [True] * spy_cnt + [False] * (pos_cnt - spy_cnt)

        all_pep = set()
        unlabeled_pep = set(unlabeled_df["seq"].to_list()) if len(unlabeled_df) > 0 else set()

        for row in labeled_df.rows(named=True):
            all_pep.add(row["seq"])
        for row in unlabeled_df.rows(named=True):
            all_pep.add(row["seq"])

        random.shuffle(is_spy_list)

        assert len(is_spy_list) == len(pos_df)
        for is_spy, row in zip(is_spy_list, pos_df.rows(named=True)):
            rows.append(
                {
                    "seq": row["seq"],
                    "sa": "NO" if is_spy else "YES",
                    "sa_real": "YES",
                    "kcat/Km": row["kcat/Km"],
                }
            )

        for row in neg_df.rows(named=True):
            rows.append(
                {
                    "seq": row["seq"],
                    "sa": "NO",
                    "sa_real": "NO",
                    "kcat/Km": row["kcat/Km"],
                }
            )

        while len(unlabeled_pep) < unlabeled_cnt:
            random_pep = "".join(random.choices(VALID_AMINO_ACIDS, k=curr_len))
            if random_pep not in all_pep:
                all_pep.add(random_pep)
                unlabeled_pep.add(random_pep)

        if unlabeled_cnt > 0:
            sampled_unlabeled = random.choices(list(unlabeled_pep), k=unlabeled_cnt)
        else:
            sampled_unlabeled = []

        for seq in sampled_unlabeled:
            rows.append({"seq": seq, "sa": "NO", "sa_real": "UNLABELED", "kcat/Km": np.nan})

        total_spy_cnt += spy_cnt
        total_pos_cnt += pos_cnt - spy_cnt
        total_neg_cnt += neg_cnt
        total_unlabeled_cnt += len(sampled_unlabeled)

    if output_path is None:
        raise ValueError("output_path is required")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    exclude_set = set(exclude_seqs)
    rows = [row for row in rows if row["seq"] not in exclude_set and is_valid_seq(row["seq"])]

    comment_lines = [
        f"# PU_stage1 dataset made by make_stage1",
        f"# labeled_path: {labeled_path}",
        f"# unlabeled_path: {unlabeled_path}",
        f"# neg_pos_ratio: {neg_pos_ratio}",
        f"# spy_ratio: {spy_ratio}",
        f"# seed: {seed}",
        f"# excluded_seqs: {list(exclude_seqs)}",
    ]
    comment_str = "\n".join(comment_lines)

    csv_str = pl.DataFrame(rows).write_csv()
    with open(output_path, "w") as f:
        f.write(comment_str + "\n" + csv_str)

    report_path = output_path.parent / "spy_dataset_report.json"
    report = {
        "method": "length_aware",
        "seed": seed,
        "spy_ratio": spy_ratio,
        "neg_pos_ratio": neg_pos_ratio,
        "max_len": max_len,
        "counts": {
            "positive": total_pos_cnt,
            "spy": total_spy_cnt,
            "negative": total_neg_cnt,
            "unlabeled": total_unlabeled_cnt,
            "total": len(rows),
        },
        "labeled_path": str(labeled_path),
        "unlabeled_path": str(unlabeled_path),
        "output_path": str(output_path),
    }
    report_path.write_text(json.dumps(report, indent=2))

    return output_path
