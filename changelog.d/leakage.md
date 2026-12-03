* **A leakage scan over its time limit stops the hypotheses that cannot block before it declines.**
  A wide table whose strong columns are each matched by the rest of the
  table asked for every permutation on every one of them: APSFailure
  (OpenML 41138) needed about two million cross-fitted fits for 29 columns
  over the skill ceiling, was predicted at 338 s against its 270 s share of
  an 1800 s budget, and was declined whole, 168 columns unchecked, which
  blocked the run under `leakage_policy='block'`. When a scan would be
  declined, `planning.ration` now asks `report.settle` which hypotheses can
  never be suspects (`weigh`: the bound at or below the ceiling, or a skill
  column matched by its rest), stops them before any permutation (their
  p-value is read as 1, valid, so the Benjamini-Yekutieli control holds),
  and counts the scan again; only a scan that still does not fit is
  declined, and the report's notes name the settled hypotheses. Settling is
  itself predicted (`settings.weighing`: `WEIGH_SECONDS` a row per weighed
  hypothesis and `RIVAL_SECONDS` a row per refit of a skill column's rest,
  measured on five tables, the line through the slowest two raised by a
  quarter) and not attempted when it alone would pass the limit, so a table
  it cannot help is declined as quickly as before. A scan within its limit
  is unchanged. APSFailure is now screened in full (no suspects). Power
  over the remaining hypotheses can be lower than an unlimited scan's, since
  the settled ones no longer raise their rank in the step-up rule.
