# Pass 1: Independent HXH Peptide Nomination

> *Archival prompt template from the multi-file candidate-selection run. Referenced CSVs and harness files live outside this stateless text prompt; use `sapiens agent-replay --pass-number 1` to verify the cached JSON outputs offline.*

You are controlled replicate 1 in the `retrieval` condition. Work in an isolated context. Your task is to nominate exactly 40 previously untested sequences from the complete frozen candidate universe.

## Files You May Read

- Candidate universe: `<run_dir>/pass1/inputs/retrieval_01.csv`
- Internal experimental reference: `data/agent_cache/internal_reference_66.csv`
- Internal-reference provenance note: `data/agent_cache/internal_reference_notes.md`
- Assay context: `data/agent_cache/assay_context.md`
- Neutral inspection harness: `<archive_dir>/scripts/candidate_harness.py`
- Output schema: `data/agent_cache/agent_output.schema.json`

Do not read SAPIENS prediction scores, ranks, uncertainties, earlier pilot outputs, other agents' work, or any unpublished project evidence outside the frozen reference table.

External scientific retrieval is permitted. Exact-sequence, motif and analogue searches are allowed. Record every consequential query. Candidate-specific claims should trace to primary research, published structures or authoritative databases where available. Reviews may orient searching; label preprints. Record an ISO-format access date for every source. Search snippets and uncited summaries are not evidence. Do not inspect any private repository file beyond the frozen files listed below.

## Shared Objective

Rank means marginal priority for experimental inclusion after higher-ranked candidates have already been included.

1. Maximize the chance that the eventual 24-sequence batch contains at least one robust candidate near or above approximately 2 x IIQ apparent kcat/KM.
2. Then maximize the number and sequence diversity of plausible candidates near or above approximately 1.2 x IIQ.
3. Use mechanistic interpretability and informative local comparisons as tertiary discriminators.

The activity levels guide reasoning. They are not predictions or eligibility thresholds. You do not have model scores and must not invent them.

## Inspection

The full CSV contains 14,852 candidates in a replicate-specific row order. Inspect it programmatically with the neutral harness or transparent code of your own. Store any custom code and intermediate files only under `<run_dir>/pass1/work/retrieval_01`. The harness contributes descriptors and similarity operations, never a chemical ranking.

Use selection seed `2026072601` for every stochastic operation you introduce. You have no fixed time, token, query or tool budget; continue until all required records are complete.

## Required Records

Write machine-readable output to `<run_dir>/pass1/outputs/retrieval_01.json` and the full observable journal to `<run_dir>/pass1/journals/retrieval_01.md`. The JSON must match the supplied schema and contain exactly 40 unique candidates copied from the assigned CSV.

For every selected sequence record:

- rank, candidate ID and sequence;
- sequence-specific rationale;
- expected advantage and main uncertainty;
- relevant internal reference IDs;
- intended comparison or portfolio role;
- closest serious alternative and why it was not preferred;
- external source IDs when retrieval informed the choice.

The journal must record consequential code or searches, descriptors, filters, candidate counts, hypotheses considered or abandoned, shortlist revisions, backtracking, random choices, and unresolved assumptions. Provide observable actions and concise scientific justifications, not private hidden chain-of-thought.

End only after validating that the JSON has ranks 1-40, 40 unique IDs and sequences, the correct condition/replicate/seed, and paths to the completed journal.
