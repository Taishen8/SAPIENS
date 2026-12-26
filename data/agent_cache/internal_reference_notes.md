# Internal Reference Provenance

The 66-row reference cohort is defined by the current consolidated registry:
31 catalytic responses were detected and 35 were tested but not detected. The
column `relative_apparent_kcat_Km_vs_IIQ` is the declared value for relative
comparisons and comes from the `2026-02-23` (batch `260223`) consolidated activity table.

Separate apparent kcat, KM and kcat/KM values are available for 27 detected
peptides from the earlier October 2025 (`2025-10 primary`) kinetic extraction. Those fits and
their `kinetic_efficiency_fold_vs_IIQ` values are retained for qualitative
mechanistic context, but they have not been harmonized with the current
consolidated relative activities. The disagreement is exposed explicitly in
`cross_source_relative_difference` and `source_compatibility`. Do not combine
the two source versions into one numerical target or interpret their difference
as a sequence effect.

Missing kinetic values remain missing. A non-detected response is an observed
assay outcome, but it is not a measured zero for kcat, KM or kcat/KM. All
kinetic quantities are apparent values for this assembly-dependent assay.

*Note:* This frozen reference pool preserves the pre-selection `260223` / `2025-10 primary`
snapshot seen by the selection agents. Final manuscript kinetic values in `data/catalysis/`
are recalibrated on the empirical `2026-12-08` (`261208`) pNP standard curve.
