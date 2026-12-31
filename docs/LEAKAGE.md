# Leakage: what the screen can and cannot tell you

This page explains one idea that decides how much to trust a score: leakage.
It is written in plain words, but the statements are exact, and every number
comes from a file in this repository that you can regenerate.

New words are in the [glossary](GLOSSARY.md). If you only want to know what to
do when a run says `PROVISIONAL`, read [When things go wrong](WHEN_THINGS_GO_WRONG.md).

## What leakage is

A **leak** is a feature whose value you would not have at the moment you use
the model, usually because it is recorded after the outcome or because of it.
The model gets part of the answer and scores far too well. On the Titanic
table, `boat` (the lifeboat) and `body` (whether the body was recovered) are
leaks for the question "who survived, predicted at boarding".

A **strong legitimate predictor** is a feature that is just very informative
and is known in time. On the breast-cancer table, the measurements of cell
size (`worst radius`, `worst area`) separate malignant from benign samples
almost perfectly, and they are measured from the image at the time of the
sample. They are not leaks.

## Why the data alone cannot tell them apart

Take two stories about one column `C` and the answer `Y`:

1. `C` is measured before `Y` is known, and it is very informative about `Y`.
2. `C` is recorded after `Y` is known, and is largely a copy of `Y`.

Both stories can produce exactly the same joint distribution of `(C, Y)`. Any
procedure that reads only the table (any function of the rows) behaves
identically under the two stories. So no test on the data alone can separate
them. This is a property of the problem (it is called **identifiability**),
not a weakness of one method. The missing fact is *when the value is known*,
and that is a fact about the world, not about the table.

Consequence: any data-only screen has **false flags** (legitimate columns it
calls suspicious) or misses leaks, and usually both. The question is only how
well the error rates are measured and what is promised.

## What the screen tests

The screen is `scmle.assurance.admissibility.screen`. For every candidate column:

1. **Skill.** Fit a small smoother of the answer on that one column, using
   cross-fitting (each row is predicted by a model that did not see it), and
   compute the held-out ROC AUC. Compare it with the same procedure on many
   shuffled copies of the answer to get a permutation p-value. A date is
   read as a count of days; free text is read by its 50 commonest words
   (one yes/no mark per word), so an answer written into a sentence
   ("customer closed the account") is seen.
2. **Pairs.** Two yes/no columns can hide the answer between them (the
   answer is "the two differ") while each alone says nothing. Each pair of
   two-level columns gets the same skill test, jointly. Pairs are tested
   only while there are no more pairs than columns; on a wider table the
   notes say the pairs were not screened.
3. **Echo.** A field written after the outcome is often the answer copied
   again with errors. The column is read as the answer itself, with no
   fitting: the share of rows where it spells the class, or for a number
   `1 - (squared error / spread of the answer)` (an R^2 with no fit). It is
   tested only when the column could pass the 0.9 association ceiling at
   all, so a strong predictor on its own scale is not asked.
4. **Missingness.** Test whether *being recorded* depends on the answer (a
   value present only for some outcomes), and whether the recorded values are
   nearly all one class ("record purity").
5. **Multiplicity.** All the p-values (skill, pairs, echo, missingness) form one family, adjusted with the
   Benjamini-Yekutieli procedure at level 0.05. This controls the **false
   discovery rate**: among the columns declared significant, the expected share
   that are truly null is at most 0.05 times the share of null columns, under
   any dependence between columns.
6. **Ceiling.** A column becomes a **suspect** only if it is significant *and*
   the lower end of a 95 percent bootstrap interval for its skill is above a
   ceiling fixed in advance (AUC 0.95; for missingness, Cramer's V 0.9; for
   an echo, agreement or unfitted R^2 0.9). Each suspect is listed once,
   however many of its tests fired.
   Significance alone is not enough, because honest strong predictors are
   significant too.

The ceilings are fixed before measuring and are not tuned to any table.

## What the guarantee is, and what it is not

**It is** a statement about a world with no excess dependence. If no column
has anything to do with the answer, the chance that the screen flags *any*
column is at most 5 percent. The repository measures this on 1000 such worlds
made from real breast-cancer columns with the answer shuffled: the screen
flagged a column in **0 of 1000** of them (95 percent Wilson interval for the
false-alarm rate: 0 to 0.38 percent). It also measures detection of planted
leaks (below).

**It is not** a statement about legitimate strong predictors. They are not null.
They do depend on the answer, and a column whose honest skill is above the
ceiling will be flagged. The false discovery rate bounds false flags *among
null columns*; it says nothing about a column that is really informative for
honest reasons. The certificate says this itself: strong legitimate predictors
are "not on the clean side: the test is expected to call those suspects".

**It is not** a proof of leakage. A flag is a suspicion that has to be settled
by provenance: when is the value known? Only a person can answer.

## What was measured

Everything below is in
[`benchmarks/leakage_screen_measurements.json`](../benchmarks/leakage_screen_measurements.json),
produced by `benchmarks/leakage_screen_measurements.py`, with the shipped
certified settings (skill ceiling 0.95, level 0.05, 199 permutations, seed 0).
"True leak" is decided by provenance, not by the data: every column of the
scikit-learn tables is a legitimate measurement; on Titanic only `boat` and
`body` are recorded after the outcome.

### Detection of planted leaks (certified)

Seven leak types were planted among real breast-cancer columns, 200 tables per
type (the certificate, `benchmarks/qualification/screen_measurements.json`):

| Planted leak | Found |
| --- | --- |
| a copy of the answer | 200 of 200 |
| a copy with 2 percent of labels flipped | 200 of 200 |
| a field derived from the answer with noise | 200 of 200 |
| a value recorded only when the answer is not one class | 200 of 200 |
| a value recorded for a quarter of one class only | 200 of 200 |
| a target mean over groups of five rows | 200 of 200 |
| three in ten rows copied across the split | 200 of 200 |

The 95 percent Wilson interval for each type (200 of 200) is 98.1 to 100
percent. Synthetic plants make detection optimistic; real leaks can be weaker.
A real column beside a plant was flagged in **67 of 2600** certification worlds
(2.03 to 3.26 percent; all 67 next to a plant, none among the null worlds).

A second, smaller check in this repository's measurements file plants each
type in 10 tables of 9 real columns plus the plant: **70 of 70** planted leaks
were flagged.

### False flags on legitimate columns (not certified, measured)

| Table | Classes | Columns | Flagged | Would stop a run under `block` |
| --- | --- | --- | --- | --- |
| breast cancer | 2 | 30 | none (0 of 30, 0.0 percent) | no |
| wine | 3 | 13 | none (0 of 13) | no |
| iris | 3 | 4 | none (0 of 4) | no |
| digits | 10 | 64 | none (0 of 64) | no |
| Titanic, as shipped | 2 | 9 | `boat`, `body`: both true leaks | yes |
| Titanic without `boat` and `body` | 2 | 7 | none (0 of 7) | no |

Read this carefully:

* On breast cancer as shipped no honest measurement is flagged (0.0 percent;
  earlier versions flagged `worst radius` and `worst area`, and which size
  measurement is flagged depends on the rows the screen sees). In the 10-table
  planting experiment **1 of 630** honest column screenings was flagged, beside
  the copied rows (the same 90 columns under each of 7 types, not independent).
* On Titanic as shipped the screen found both real leaks (2 of 2) and flagged
  nothing legitimate (0 of 7). Without the two leaks, it flagged nothing.
* The screen has a certificate per kind of target, each measured on a real
  table with the same floors (1,000 null worlds, 200 plants per leak type):
  two classes on breast cancer, up to ten classes on digits, and a
  continuous target on diabetes (`benchmarks/qualification/screen_measurements.json`).
  The certificates are evidence about the screen, reported in every run's
  notes; they do not switch it on or off. What decides whether a flag may stop
  a run is the probe on that run's rows, for two classes and more alike.
* A field derived by splitting a continuous target at its median explains
  about 60 percent of the target's variance, which an honest strong predictor
  can also reach, so the skill mechanism does not call it a suspect. A field
  derived by finer bucketing (deciles) is found.
* This is six tables. Do not read 0 of 30 as a general rate: the 67 worlds
  above show that strong honest predictors beside a leak can be flagged.

### The screen runs inside the time budget

The screen is part of the run, so it is bounded by the project's
`--budget` (default 1800 seconds) and not by the clock. Its work is the
number of cross-fitted fits: permutations x skill columns x classes (one
versus rest above two classes). Each scan is predicted to take 1 second plus
8.0e-8 seconds per row per fit for classification (1.2e-8 for regression),
measured on one thread, the slowest case. The real scan and the planted
probe together may take 15 percent of the budget: the real scan first, the
probe from what is left (a probe that does not fit is recorded as "probe not
run"). The cap is arithmetic on rows, work and budget, so the same table
gets the same flags on every machine. A breast-cancer sized table (455 rows,
72,000 fits) is predicted at 3.6 s and is screened under any budget from
120 s. Digits (64 columns, 10 classes, about 3.6 million fits on 1,437 rows)
is predicted at about 415 s, more than the 270 s that 15 percent of the
default 1800 s budget allows, so it is **not run** under the default budget;
it needs `--budget 2800` or more.

A screen that does not run is never a clean bill. The run says so in the last
line of its summary, for example `WARNING leakage screen NOT RUN for 64 columns
(work limit for a 120 s time budget): these columns are unchecked, not clean;
raise --budget or screen fewer columns`. The same sentence is the first
warning of the plan and the profile, the first finding of `report.html` and a
`leakage_screen` entry in `diagnostics/decision_log.json`; the test score is
labelled `PROVISIONAL: leakage screen incomplete`. `--leakage warn`
trains on and says so; `--leakage block` **refuses** to run, because
`block` means do not train on unchecked suspicion (choose `warn`, or raise the
budget, to proceed). A table that needs more than 100,000 permutations is
reported the same way. The statistics of the screen did not change; only the
point at which it declines did, so the certificate is unchanged in content.
Before declining, a scan over its limit stops the hypotheses that cannot be
suspects (`report.Trial.settle`: a bound at or below the ceiling, or a skill column
matched by the rest of its table; `tests/unit/test_leakage_settle.py::TestLeakageSettle::test_strong_columns_with_company_fit_a_tight_limit`). It does this when the predicted cost of
settling (`settings.Cost.settling`) fits, and declines only if the scan still does
not fit; the report's notes name the settled hypotheses.

### Reproduce

```bash
git clone https://github.com/sachncs/scmle
cd scmle
python -m benchmarks.leakage_screen_measurements --check
python -m benchmarks.qualification.screen_certify --check
```

Run both from a source checkout (they read `tests/fixtures/titanic_extract.csv`
and the certificate files). The first re-measures every table and compares
the result with the committed file; it takes about a minute, and `--write`
rewrites the file. The second checks that each certificate was measured on
the screen's current code; `--write` re-measures the 1000 null worlds and the
planted leaks.

## What the product does about it

The aim is a **qualification instrument**: it attaches evidence and a tier to
its claims and says what it found, instead of handing you a silent verdict.
For leakage:

* **It trains and reports loudly.** The default `leakage_policy` is `warn`. The
  run logs a line naming the flagged columns, labels the score
  `test (PROVISIONAL: N flagged column(s) not attested: ...)` on its last line
  and in the first line of `report.html`, and lists the suspicions under
  "Findings" at the top of the report.
* **It does not refuse by default.** Stopping by default would stop honest
  analyses (it would stop breast cancer). A default silence was also wrong: an
  earlier version printed nothing at the end of a run that scored 0.988 on
  Titanic because of two leaks. Loud, labelled, and settled by a person is the
  middle path.
* **It lets you stop.** `--leakage block` (opt-in) refuses a run that has
  a flagged column. A flag is a column whose test is significant after the
  Benjamini-Yekutieli step over permutation p-values and whose effect bound is
  above the pre-registered ceiling. The false-alarm control holds by
  construction on any rows that can be shuffled within their groups or time
  blocks, so no certificate is needed to act on a flag. What a clean result
  means is measured on each run's own rows: the screen also screens a copy
  with one planted leak of each type (a copy, a noisy copy, a field derived
  from the target, a value recorded for part of the target's range, a value
  recorded for a few rows of one class or band), with the same settings,
  groups, time blocks and budget. A plant it did not find is logged as a
  WARNING and recorded in the run: a leak of that kind may remain undetected
  on these rows (usually because there are too few of them). Use `block` when
  no one can attest where each value comes from, and in regulated settings
  where no unexplained column is allowed to reach a model.
* **In a charter run it withholds.** A suspect is left out of the
  features until a person attests it. With a valid attestation the column is
  kept and recorded at tier `attested`, never `confirmed`.

What a tier does and does not say here: the tier of a **claim** (`confirmed`,
`attested`, `unverified`) is about the one-time test on the sealed rows. In
the breast-cancer charter runs below, the claims "worst radius is associated
with the answer" were `confirmed` even though the column was flagged and not
attested. That is true as a statement about association, and says nothing about
provenance. Provenance is recorded separately, per feature, in
`admissibility_table.json` (`unverified`, `attested`). Making a claim's tier
depend on the provenance of a column it uses would be a new rule. It has not
been designed or built, and this page does not claim it.

## How to settle a flag

Ask: **when is this value known?**

### Titanic: the value is not known in time

`boat` and `body` are only known after the sinking. Declare them (in the
source checkout above, the Titanic extract is
`tests/fixtures/titanic_extract.csv`; in the folder of
[Start here](START_HERE.md) it is `titanic.csv`):

```bash
scmle run tests/fixtures/titanic_extract.csv --target survived --unavailable boat body \
  --budget 120 --workers 2 --output-dir runs
```

The flag is gone, the label is gone, and the exam ROC AUC falls from 0.988 to
the honest 0.885 (see [Start here](START_HERE.md), Steps 4 and 6).

### Breast cancer: the value is known in time

Suppose a pathologist confirms that `worst radius`, `worst perimeter` and
`worst area` are computed from the same image at the time the sample is taken,
so they are available at prediction. Settling the flag means recording that,
with a name, a statement and an expiry. Attestations are used in charter runs.

To follow along, make a demonstration signing key and a charter template:

```bash
export SCMLE_SIGNING_KEY=$(python -c "import secrets; print(secrets.token_hex(32))")
scmle charter init charter2.json
```

Then write the table (it ships with scikit-learn) and fill in the charter, with
a 10 percent confirmation set:

```python
import json

from sklearn import datasets

datasets.load_breast_cancer(as_frame=True).frame.to_csv(
    "cancer.csv", index=False
)
with open("charter2.json") as file:
    charter = json.load(file)
charter["question"] = (
    "Which measurements of a sample are linked to the diagnosis?"
)
charter["estimand"].update(
    population="every sample of cancer.csv",
    target="target",
    moment="imaging",
    intercurrent=[{"event": "none", "strategy": "not applicable"}],
    summary="rank correlation with the diagnosis",
)
charter["unit"] = "sample"
charter["population"] = "every sample of cancer.csv"
charter["sets"]["confirmation"] = 0.1
with open("charter2.json", "w") as file:
    json.dump(charter, file, indent=2)
```

```bash
scmle charter sign charter2.json
```

The file (`att2.json`; `scope` must be the `charter_hash` of your signed
charter, so an attestation cannot be reused for another analysis):

```json
{
  "schema_version": 2,
  "attestations": [
    {
      "column": "worst area",
      "attestor": "A. Pathologist",
      "role": "data owner",
      "statement": "Measured from the same image as every other column, when the sample is imaged; available at prediction.",
      "evidence": "imaging protocol v2, section 4",
      "date": "2026-11-05",
      "expires": "2027-11-05",
      "scope": "<the charter_hash of your signed charter>",
      "seconds": 0
    }
  ]
}
```

All nine keys are required for each entry (one entry per column). `expires`
must not be before `date`. To write it for all three columns, with the hash
of `charter2.json`:

```python
import json

with open("charter2.json") as file:
    scope = json.load(file)["charter_hash"]
statement = (
    "Measured from the same image as every other column, when the sample is "
    "imaged; available at prediction."
)
entries = [
    {
        "column": column,
        "attestor": "A. Pathologist",
        "role": "data owner",
        "statement": statement,
        "evidence": "imaging protocol v2, section 4",
        "date": "2026-11-05",
        "expires": "2027-11-05",
        "scope": scope,
        "seconds": 0,
    }
    for column in ("worst radius", "worst perimeter", "worst area")
]
with open("att2.json", "w") as file:
    json.dump({"schema_version": 2, "attestations": entries}, file, indent=2)
```

The run is told about the file with `--attestations att2.json`:

```bash
scmle run cancer.csv --target target --charter charter2.json \
  --attestations att2.json --budget 120 --workers 2 --output-dir runs_att
```

What happened in the real runs (charter with a 10 percent confirmation set; all
three columns attested in the file):

Without the file, the run quarantined the flagged `worst area`:

```text
"quarantined": {"worst area": "availability at serving is unknown; as-of rule is unverified; leakage suspicion with no as-of evidence"}
```

With the file, nothing was quarantined, `worst area` was kept at tier
`attested` (and `admit_flagged`), and the run noted for the other two columns:

```text
attestation for 'worst radius' unused: the screen did not flag it
attestation for 'worst perimeter' unused: the screen did not flag it
```

Two things to notice. The charter run's screen looks at the exploration rows
only, which are fewer than the development rows, so it flags fewer columns
(the lower bound on skill falls below the 0.95 ceiling for some of them). And
the run's last line still said
`PROVISIONAL: 2 flagged column(s) not attested: worst perimeter, worst radius`,
because the development-row screen flagged them and the attestation was unused.
That label is conservative; it is a known rough edge (see
[Beginner findings](BEGINNER_FINDINGS.md)).

An attestation is as good as the person. SCMLE records who said it, for which
analysis, until when. It does not check that they were right.

## When to use block

Choose `--leakage block` when:

* no person can tell you when each value is known;
* the work is regulated, and no unexplained strong column is allowed to reach
  a model;
* you would rather stop and ask than read a label.

The price is false stops on honest analyses: strong legitimate predictors can
be flagged, and a person settles them with an attestation.

## Summary

| Claim | True? |
| --- | --- |
| The screen finds planted leaks | yes: 200 of 200 per type on each certification table; every run reports which plants it finds on its own rows |
| The screen almost never flags a world with no dependence | yes: 0 of 1000 |
| A flag means leakage | no: a flag is a suspicion |
| The screen flags legitimate strong predictors | yes, beside a leak: 67 of 2600 certification worlds on breast cancer; 0 of 30 on the table as shipped |
| No flag means no leak | no: a leak spread over three or more columns, or over two columns with more than two levels, is not seen; pairs of two-level columns are tested only while there are no more pairs than columns |
| A person can settle a flag | yes, by provenance: declare it unavailable or attest it |

## Duplicated records across the split

The screen also tests for duplicated records, a leak where a row and its
copy fall on both sides of the split. It counts how often each record
occurs over every row, not the subsample, and tests the number of records
seen twice against the most a sample from any population holds given those
seen once and three times (`E[f2]^2 <= 1.5 E[f1] E[f3]`), so a table's own
natural duplicates set its allowance.

The rows it counts can include the test rows: `Vetting.vet` takes them as
`counted`, every row the split saw. The test rows enter only as their
records' multiplicity counts (`f1`, `f2`, `f3`); no value of theirs is
fitted, and the skill, echo and missingness tests read the development
rows alone. Counting them matters because a copy and its source on
opposite sides of the split are each seen once among the development
rows, so the copies that leak show up only when the test rows are counted
too (`tests/unit/test_screen_counted.py::TestPlantedDuplicates::test_a_planted_copy_straddling_the_split_blocks`).

On 2026-12-26 the profiler forwards `counted` when it is given it, but
the pipeline's surveying stage does not yet pass it, so a run counts the
development rows only.

## The holistic leakage tests

The holistic assessment (see [`EVALUATION.md`](EVALUATION.md)) reports the
screen in its coverage matrix without screening again. Three tests read
the screen report kept in the dataset profile, each for the mechanisms of
its catalogue id, and keep the screen's own rule: a certified suspect
(significant at the Benjamini-Yekutieli level, its bound above the
mechanism's ceiling, its mechanism `gating`) fails; an uncertified
suspect, a column the screen left untested, or a planted leak of the kind
it missed on these rows reads `unassessable` with that reason; only a
screen that tested every column, found every plant of the kind and raised
no suspicion of the kind passes.

| Test | Id | Mechanisms read |
| --- | --- | --- |
| `leakage_contamination` | K5 | `duplication` (records copied across the split) |
| `leakage_target` | K6 | `skill`, `missingness`, `record_purity`, `echo`, and the `dated` and `declared` readings of the declarations |
| `leakage_preprocessing` | K7 | `encoding` (a target mean computed before the split) |

Beside them, `quality_labels` (K2) reads the label-noise check of the same
profile, and `quality_schema` (K1) reads `unassessable`: the pipeline runs
no schema and constraint gate, so there is nothing stored to read, and
the leakage release gate reads K5-K7 without it
([`EVALUATION.md`](EVALUATION.md#the-default-release-gates)). K7 does
not claim that the pipeline fits its own steps inside the folds; no stored
check records that.
