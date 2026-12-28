# Scripts

Release and repository controls. None of them is imported by the package; CI,
the release workflow and `release_preflight.sh` call them, and each has a unit
test under `tests/unit/`. Run any script with `uv run python scripts/<name>.py`.

| Script | What it enforces | Called by |
| --- | --- | --- |
| `check_api_compatibility.py` | The pinned public names, by defining module, match the snapshot in `tests/fixtures/public_api.json`. The package root exports nothing. | `ci.yml`, preflight |
| `check_pytest_skips.py` | Every skip is listed in `pytest_skip_manifest.json` with a reason; any xfail fails. | every test job |
| `pytest_skip_manifest.json` | The approved skips and their reasons (data for the script above). | `check_pytest_skips.py` |
| `check_test_stability.py` | Repeats tests and applies the quarantine policy in `tests/quarantine.json` (owner, reason, expiry). | `full-suite.yml` |
| `check_mutation_score.sh` | Mutation score of the critical modules in `setup.cfg` is at least the given minimum (default 70). | `full-suite.yml` |
| `check_dependency_licenses.py` | The runtime dependency closure has a license record and no copyleft license. | `ci.yml` |
| `vuln_gate.py` | A scanner report (pip-audit or Trivy JSON) has no blocking finding under `deploy/vuln-policy.json`; fails closed on an empty or unreadable report. Implementation: `scmle.deploy.vuln_gate`. | generated `build.sh` |
| `make_demo_data.py` | The datasets of the local demo in `deploy/local/data/` match their generator (`--check`). | tests |
| `export_locked_requirements.sh` | `deploy/requirements.lock` equals the hashed export of `uv.lock` (`--check`). | `make lock-check` |
| `make_serving_golden.py` | The golden expected outputs in `deploy/local/golden/` equal the closed form of the hand-written reference model (`--check`). | tests |
| `check_serving_parity.py` | A running service returns the golden labels and probabilities within the declared tolerance, with version and artifact digest. | local demo, tests |
| `trace_model.py` | Walks a trail folder as a reviewer would, using only the retained records and the standard library: sealed files, signatures, joins between records, thresholds, the ledger chains and the observed outcomes against the approved range. | `tests/unit/test_trace_model_script.py`, reviewers |
| `sample.py` | Rebuilds the sample trail in `tests/fixtures/trail_sample` from a real run of the Titanic extract (frame, charter, run, package, registry, loop, trail build) with the demonstration keys, and writes `summary.json` with what was and was not run. | maintainers, when a retained record changes layout; `tests/unit/test_sample_script.py` |
| `verify_hosted_controls.py` | Workflows pin every action to a commit SHA, never use `pull_request_target`, mention no long-lived cloud key, and keep their required control steps; optionally probes a live Pages URL with unauthenticated GETs. | `ci.yml`, `pages.yml`, `site.yml` |
| `structure.py` | Counts modules, classes and functions over the size limits in `acceptance.toml`, multi-word (snake_case or CamelCase) names, leading-underscore names and `dict[str, Any]` annotations; fails when any count is above `structure.json`, so the restructure and the naming rule only move one way. `--write` records a lower count. `--simulate layers.toml` applies a layer map to the import graph (function-level and `TYPE_CHECKING` imports included) and prints every import that breaks the layer order and the largest package cycle; `layer_breaks` budgets that count for the recorded map. | `ci.yml` (`quality` job), `tests/unit/test_structure_script.py` |
| `layers.toml` | The package layer map (phase 3, DES-13): the layer order and the module moves, step by step. Read by `structure.py --simulate` and `move.py`. | `structure.py`, `move.py` |
| `structure.json` | The accepted counts (data for the script above). | `structure.py` |
| `parity.py` | Prints the status of every certified gate; run in the checkout and in a clean environment with the built wheel installed, the two outputs must be identical, so no certificate store can be left out of the wheel (ERR-1). | `ci.yml` (`package` job), `tests/unit/test_parity_script.py` |
| `verify_release_artifacts.sh` | Two builds are byte-identical and the wheel installs and runs without an index. | `ci.yml`, `release.yml` |
| `verify_external_release.py` | After publishing, the public tag and the PyPI files match the locally built artifacts by digest. | `release.yml` |
| `verify_release_review.py` | An independent release-review record covers every required claim for an exact commit. | release review ([`docs/RELEASING.md`](../docs/RELEASING.md)) |
| `release_preflight.sh` | Runs the whole local release evidence chain: build, lint, types, bandit, pip-audit, API check, tests. | `release.yml`, maintainers |
| `admit.py` | Runs a heavy command (tests, coverage, mutation, profiling) only when the one-minute load average and free memory allow, within a limited number of slots, with math-library threads set to 1. Not run by CI; a maintainer tool for a shared machine. | maintainers, `tests/unit/test_admit_script.py` |
| `check_justified.py` | Lists functions and classes that nothing justifies: unreferenced, referenced only by tests, pass-throughs, getters, stateless one-method classes and single-implementation interfaces. Static and by name, so it under-reports; `justified_dynamic.txt` declares names used through run-time-built names, each with a reason, and `justified_reviewed*.txt` records candidates a reviewer decided to keep (one definition and shape per line, with a reason). CI fails on every shape except `single use`, which is a judgement call and is only reported; `--strict` fails on any candidate. A new pass-through, getter or interface needs either a reason line or a rewrite. | CI (`quality` job), maintainers, `tests/unit/test_check_justified_script.py` |
| `justified_dynamic.txt` | The declared run-time-built names (data for the script above). | `check_justified.py` |
| `justified_reviewed*.txt` | Reviewed keeps, `MODULE NAME SHAPE reason` per line (data for the script above). | `check_justified.py` |
| `keys.py` | `docs/record_keys.json` (old -> new key of every stored record kind, read from the approved stage B vocabularies committed in `scripts/vocabulary/`) and `docs/RECORD_KEYS.md`, rendered from that JSON; `--check` fails when either file differs from the vocabularies. | maintainers, `tests/unit/test_keys_script.py` |
| `recite.py` | Moves the doc-line citations in `tests/` (`X.md:12`, `X.md:12-15` or `X.md#L12-L15`, for `README.md`, every Markdown file under `docs/` including `docs/preregistration`, and every site source under `website/src`) after a doc is edited, so the C12 links (`benchmarks/evidence/guarantees.py`) keep pointing at the same sentences. Both ends of a range move, and a line reworded in place is followed (`KIN`); a cited line deleted or reworded beyond recognition is kept and named as lost. Run it once after editing a doc, before committing; a citation not yet committed or already renumbered stays, so a second run moves nothing. `--check` names stale citations and exits 1, `--history` repairs citations committed out of step from each line's commit, and `--base REF --docs DOC...` handles a further round of doc edits since REF. | maintainers, `tests/unit/test_recite_script.py` |

Adding a script: give it an argparse interface and a docstring, add a test,
wire it into a workflow, and add a row here. Scripts that nothing calls are
deleted.
