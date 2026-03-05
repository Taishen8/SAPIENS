"""Aggregate Votes: Majority voting from LLM results.

This module provides pure functions for:
- Parsing JSONL files from LLM batch API responses
- Filtering valid peptide sequences
- Majority voting across multiple rounds
- Transforming and deduplicating results
"""

from peptide_pipeline.aggregate_votes.voting import (
    parse_jsonl_to_df,
    filter_df,
    df_voting,
    transform_df,
    dedup_df,
)

__all__ = [
    "parse_jsonl_to_df",
    "filter_df",
    "df_voting",
    "transform_df",
    "dedup_df",
]
