from __future__ import annotations

import re
from pathlib import Path

import jsonlines
import numpy as np
import polars as pl

from peptide_pipeline.aggregate_votes.schemas import (
    VALID_AMINO_ACIDS,
    MEANINGLESS_STRINGS,
    MAX_SEQUENCE_LENGTH,
    DEFAULT_VOTING_THRESHOLD,
)


def _remove_think_tags(text: str) -> str:
    texts = text.split("<think>")
    return texts[-1].split("</think>")[0]


def parse_jsonl_to_df(input_file: Path | str, remove_thinking: bool = True) -> pl.DataFrame:
    all_results: list[dict[str, str]] = []
    paper_content: dict[str, str] = {}

    with open(input_file, "r", encoding="utf-8", errors="replace") as f:
        results = jsonlines.Reader(f)
        for result in results:
            paper = result["custom_id"]
            marker_str = result["response"]["body"]["choices"][0]["message"]["content"]
            paper_content[paper] = _remove_think_tags(marker_str) if remove_thinking else marker_str

    for paper, marker_str in paper_content.items():
        for line in marker_str.split("\n"):
            line = line.strip()
            if not (line.startswith("|") and line.endswith("|")):
                continue
            if re.match(r"^[\|\-\s]+$", line):
                continue

            cells = [cell.strip() for cell in line.split("|")[1:-1]]
            if "peptide" in cells[0].lower():
                continue
            if len(cells) != 4:
                continue

            all_results.append({
                "paper_name": paper,
                "peptide_sequence": cells[0],
                "n_term_modification": cells[1],
                "c_term_modification": cells[2],
                "self_assembly": cells[3],
            })

    return pl.DataFrame(all_results).unique()


def filter_df(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    good_rows: list[dict[str, str]] = []
    bad_rows: list[dict[str, str]] = []

    for row in df.rows(named=True):
        row = dict(row)
        is_good = True

        for s in MEANINGLESS_STRINGS:
            row["peptide_sequence"] = row["peptide_sequence"].replace(s, "")

        if any(aa not in VALID_AMINO_ACIDS for aa in row["peptide_sequence"]):
            is_good = False
        if "cycl" in row["paper_name"].lower():
            is_good = False
        if not ("no" in row["self_assembly"].lower() or "yes" in row["self_assembly"].lower()):
            is_good = False
        if len(row["peptide_sequence"]) > MAX_SEQUENCE_LENGTH:
            is_good = False

        if not is_good:
            bad_rows.append(row)
            continue

        row["self_assembly"] = "YES" if "yes" in row["self_assembly"].lower() else "NO"
        good_rows.append(row)

    return pl.DataFrame(good_rows), pl.DataFrame(bad_rows)


def df_voting(df_list: list[pl.DataFrame], voting_thresh: int = DEFAULT_VOTING_THRESHOLD) -> pl.DataFrame:
    df_list = [
        df[["paper_name", "peptide_sequence", "self_assembly"]].unique()
        for df in df_list
    ]
    all_df = pl.concat(df_list)
    counts = all_df.group_by(["paper_name", "peptide_sequence", "self_assembly"]).len()
    counts = counts.filter(pl.col("len") >= voting_thresh)
    return counts[["paper_name", "peptide_sequence", "self_assembly", "len"]]


def transform_df(df: pl.DataFrame) -> pl.DataFrame:
    rows: list[dict[str, str | float]] = []
    for row in df.rows(named=True):
        rows.append({
            "seq": row["peptide_sequence"],
            "sa": row["self_assembly"],
            "kcat/Km": np.nan,
        })
    return pl.DataFrame(rows).unique()


def dedup_df(df: pl.DataFrame) -> pl.DataFrame:
    if len(df) == 0:
        return df

    yes_seqs: set[str] = set()
    cat_seqs: set[str] = set()

    for row in df.rows(named=True):
        if row["sa"] == "YES":
            yes_seqs.add(row["seq"])
        if not np.isnan(row["kcat/Km"]):
            cat_seqs.add(row["seq"])

    df = df.filter(~(pl.col("seq").is_in(yes_seqs) & (pl.col("sa") != "YES")))
    df = df.filter(~(pl.col("seq").is_in(cat_seqs) & (pl.col("kcat/Km").is_nan())))
    return df.unique()


def run_voting_pipeline(
    input_files: list[Path],
    voting_thresh: int = DEFAULT_VOTING_THRESHOLD,
    remove_thinking: bool = True,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    df_list: list[pl.DataFrame] = []

    for input_file in input_files:
        df = parse_jsonl_to_df(input_file, remove_thinking=remove_thinking)
        good_df, _ = filter_df(df)
        df_list.append(good_df)

    if not df_list:
        empty_voted = pl.DataFrame(schema={
            "paper_name": pl.Utf8,
            "peptide_sequence": pl.Utf8,
            "self_assembly": pl.Utf8,
            "len": pl.Int64,
        })
        empty_dataset = pl.DataFrame(schema={
            "seq": pl.Utf8,
            "sa": pl.Utf8,
            "kcat/Km": pl.Float64,
        })
        return empty_voted, empty_dataset

    voted_df = df_voting(df_list, voting_thresh)
    dataset_df = transform_df(voted_df)
    dataset_df = dedup_df(dataset_df)

    return voted_df, dataset_df
