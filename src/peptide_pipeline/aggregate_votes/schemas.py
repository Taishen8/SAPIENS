"""Expected JSONL schema for LLM batch API responses.

Input JSONL format (OpenAI Batch API response):
{
    "custom_id": "paper_name_identifier",
    "response": {
        "body": {
            "choices": [{
                "message": {
                    "content": "| Peptide Sequence | N-term | C-term | Self-Assembly |\\n|---|---|---|---|\\n| IHIHIQI | None | None | YES |"
                }
            }]
        }
    }
}

The content field contains a markdown table with columns:
- Peptide Sequence: amino acid sequence (uppercase letters)
- N-term Modification: N-terminal modification (or None)
- C-term Modification: C-terminal modification (or None)
- Self-Assembly: YES or NO

Output schemas:

voted.csv:
- paper_name: str - source paper identifier
- peptide_sequence: str - amino acid sequence
- self_assembly: str - "YES" or "NO"
- len: int - vote count

voted_stage4_dataset.csv:
- seq: str - amino acid sequence
- sa: str - "YES" or "NO"
- kcat/Km: float - NaN (placeholder for catalytic data)
"""

from typing import TypedDict


class LLMResponseChoice(TypedDict):
    message: dict[str, str]


class LLMResponseBody(TypedDict):
    choices: list[LLMResponseChoice]


class LLMResponse(TypedDict):
    body: LLMResponseBody


class LLMBatchResult(TypedDict):
    custom_id: str
    response: LLMResponse


VALID_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")

MEANINGLESS_STRINGS = ("*", "<sup>", "</sup>", " ", "<b>", "</b>")

MAX_SEQUENCE_LENGTH = 30

DEFAULT_VOTING_THRESHOLD = 9
