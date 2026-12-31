# Documentation

Pick the page that matches what you are trying to do.

## New here? Read these first

You need no data-science background. Start with the first page and follow it
in order.

| Need | Page |
| --- | --- |
| Build, check, ship, monitor and roll back a first model, step by step | [`START_HERE.md`](START_HERE.md) |
| Every word you will meet, with an example and why it matters | [`GLOSSARY.md`](GLOSSARY.md) |
| The questions to answer before you run (target, metric, grouping, time, costs, what not to use) | [`DECISIONS.md`](DECISIONS.md) |
| How to read the report, the tiers and the claims; good versus suspicious results | [`READING_RESULTS.md`](READING_RESULTS.md) |
| When a run stops, a gate fails or an alarm fires: what it means and what to do | [`WHEN_THINGS_GO_WRONG.md`](WHEN_THINGS_GO_WRONG.md) |
| Why a leakage flag is a suspicion, with measured error rates and how to settle it | [`LEAKAGE.md`](LEAKAGE.md) |
| What SCMLE does not do or has not proven | [`WHAT_SCMLE_CANNOT_DO.md`](WHAT_SCMLE_CANNOT_DO.md) |
| What went wrong or was confusing when the beginner path was run | [`BEGINNER_FINDINGS.md`](BEGINNER_FINDINGS.md) |

## Use it

| Need | Page |
| --- | --- |
| Learn by example, end to end | [`TUTORIAL.md`](TUTORIAL.md) and [`../examples/`](../examples/README.md) |
| Run it from a shell | [`CLI.md`](CLI.md) |
| Configure fairness and the holistic assurance (keys, defaults, refused old keys) | [`CONFIG.md`](CONFIG.md) |
| Know what a run leaves behind | [`ARTIFACTS.md`](ARTIFACTS.md) |
| See which parts of the API are stable | [`API_STABILITY.md`](API_STABILITY.md) |
| Find what a renamed function or class is called now | [`RENAMES.md`](RENAMES.md) |
| Find what a renamed key in a stored record is called now (for your own scripts) | [`RECORD_KEYS.md`](RECORD_KEYS.md) |
| Choose extras and see dependency policy | [`DEPENDENCIES.md`](DEPENDENCIES.md) |

## Understand it

| Need | Page |
| --- | --- |
| How the system is built and extended | [`ARCHITECTURE.md`](ARCHITECTURE.md) |
| What every run tests beyond the score: the holistic suite, coverage matrix, statuses, multiplicity, release gates and opt-ins | [`EVALUATION.md`](EVALUATION.md) |
| Fairness on AIF360: the tests, the gaps SCMLE fills, mitigation and the fairness gate | [`FAIRNESS.md`](FAIRNESS.md) |
| Evasion, poisoning, extraction, corruption and shift tests, and their budgets | [`ROBUSTNESS.md`](ROBUSTNESS.md) |
| Membership, attribute and reconstruction attacks, DP audits, personal data and released tables | [`PRIVACY.md`](PRIVACY.md) |
| SHAP, LIME, anchors and ALE, and the checks that decide whether to trust an explanation | [`EXPLAINABILITY.md`](EXPLAINABILITY.md) |
| The model card (version 3): its fields, sections and reconciliation | [`MODEL_CARD.md`](MODEL_CARD.md) |
| How evidence and feedback drive changes | [`OPERATING_LOOP.md`](OPERATING_LOOP.md) |
| What runs without a person, and what still asks one | [`AUTONOMY.md`](AUTONOMY.md) |
| Which cited methods were checked against their papers | [`LITERATURE_CHECK.md`](LITERATURE_CHECK.md) |
| Which task families and modalities are qualified, partial or not supported, and why none is yet qualified | [`BREADTH.md`](BREADTH.md) |
| How well it works, and how we check | [`BENCHMARKS.md`](BENCHMARKS.md) and [`../benchmarks/`](../benchmarks/README.md) |

## Operate and release it

| Need | Page |
| --- | --- |
| Threat model and controls | [`SECURITY.md`](SECURITY.md) (reporting: [`../SECURITY.md`](../SECURITY.md)) |
| Run the whole lifecycle locally | [`LOCAL.md`](LOCAL.md) |
| What the service promises: endpoints, limits, objectives | [`SERVICE_SLO.md`](SERVICE_SLO.md) |
| Who may call the service, tenant isolation, audit | [`TENANT_ISOLATION.md`](TENANT_ISOLATION.md) |
| One workflow for ingest, train, evaluate, monitor, batch predict; approval, schedule | [`ORCHESTRATION.md`](ORCHESTRATION.md) |
| Run one job spec locally; roles, budget, resume | [`PORTABLE_TRAINING.md`](PORTABLE_TRAINING.md) |
| Object stores, snapshots, quality gates, incremental processing | [`GOVERNED_DATA.md`](GOVERNED_DATA.md) |
| Operate a deployed model: telemetry, incidents, retraining, recovery | [`OPERATIONS.md`](OPERATIONS.md) |
| Prove recovery works before release | [`OPERATIONS_REHEARSAL.md`](OPERATIONS_REHEARSAL.md) |
| Follow one deployed model from the business question to observed outcomes, from retained records only | [`TRAIL.md`](TRAIL.md) |
| Cut a release | [`RELEASING.md`](RELEASING.md) and [`../scripts/`](../scripts/README.md) |

The hosted site, [sachncs.github.io/scmle](https://sachncs.github.io/scmle/),
is built from `website/` and covers the same ground in a browsable form.
