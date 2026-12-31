# Renames

Names renamed under the single-word naming rule: classes are nouns, functions
are verbs, attributes are adjectives, and snake_case is kept only where no
single word fits. Each entry is `old -> new`, grouped by module. Signatures
and behaviour are unchanged; replace the old name to migrate. Renames of
names in the public API snapshot are also listed in the changelog.

## `scmle.api.non_tabular`

- `raster_scope` -> `delimit`
- `fixed_scope` -> `invariant`
- `capability_for_adapter` -> `entitle`
- `check_observed_adapter` -> `conform`

## `scmle.api.project`

- `build_parameter_estimation_declaration` -> `declare`
- `read_declaration_envelope` -> `unwrap`
- `restore_parameter_estimation_declaration` -> `restore`
- `bind_parameter_estimation_evidence` -> `bind`
- `persist_parameter_estimation_evidence` -> `persist`
- `require_treatment_column` -> `locate`
- `estimate_parameters_for_project` -> `estimate`
- `verify_existing_curation` -> `verify`
- `check_manifest_matches_adapter` -> `conform`
- `publish_curation_artifact` -> `emplace`
- `parameter_estimation_declaration_digest` -> `fingerprint`

## `scmle.api.results`

- `unattested_suspects` -> `suspect`
- `feature_importance` -> `salience`
- `health_label` -> `diagnose`
- `meets_criteria` -> `accomplished`
- `claim_tiers` -> `tally`

## `scmle.api.sequential`

- `resolve_tabular_input` -> `tabulate`

## `scmle.artifacts.bundle`

- `installed_versions` -> `detect`
- `minor_version` -> `truncate`
- `sign_manifest` -> `sign`
- `verify_core_files` -> `authenticate`
- `verified_member_path` -> `resolve`
- `shifted_interval` -> `reweight`
- `installed_distributions` -> `inventory`
- `prepare_frame` -> `prepare`
- `require_conformal` -> `require`
- `verify_round_trip` -> `roundtrip`
- `file_sha256` -> `shasum`
- `novelty_of` -> `atypical`
- `read_manifest_and_schema` -> `unpack`
- `series_builder` -> `assemble`
- `attach_shift_weights` -> `tilt`
- `load_monitoring_members` -> `hydrate`
- `write_monitoring_members` -> `persist`
- `load_interval_members` -> `restore`
- `rank_for_labeling` -> `prioritize`
- `compatibility_problems` -> `incompatibilities`
- `Bundle.export_service(destination, signing_key)` -> `scmle.inference.packaging.scaffold(bundle, destination, signing_key=signing_key)` (the method was a pass-through and is removed)

## `scmle.artifacts.claims_audit`

- `coverage_status_problems` -> `reconcile`
- `evaluate_attestation` -> `assess`
- `baseline_report_problems` -> `misnamed`
- `check_replay` -> `rederive`
- `decision_file_problems` -> `tampered`
- `show_claim` -> `inspect`
- `read_claims` -> `recall`
- `read_ledger` -> `rehydrate`
- `check_charter` -> `authenticate`
- `check_stage_two` -> `tally`
- `check_control` -> `witness`
- `check_coverage_claim` -> `corroborate`
- `custody_open_finding` -> `openings`
- `evaluate_attestations` -> `vet`
- `ledger_header_mismatches` -> `compare`
- `list_claims` -> `inventory`
- `registered_rows` -> `enrolled`
- `check_claims_against_ledger` -> `crosscheck`
- `unregistered_coverage_finding` -> `orphaned`
- `check_attestations` -> `vouch`
- `check_coverage_confirmation` -> `reconfirm`
- `check_custody` -> `custodial`
- `is_confirmed` -> `upheld`

## `scmle.artifacts.reproducibility`

- `trial_identity` -> `identify`
- `structural_differences` -> `compare`
- `load_run` -> `reread`
- `compare_runs` -> `judge`
- `ReplayVerdict` -> `Comparison`

## `scmle.artifacts.store`

- `RunStore` -> `Workspace`

## `scmle.cli`

- `PlanCommand` -> `Plan`
- `RunCommand` -> `Run`
- `ResumeCommand` -> `Resumption`
- `CatalogCommand` -> `Cataloging`
- `read_raw_bytes` -> `read`
- `PredictCommand` -> `Prediction`
- `BatchCommand` -> `Batch`
- `ExportOnnxCommand` -> `Export`
- `PackageCommand` -> `Packaging`
- `CharterCommand` -> `Charter`
- `LoopCommand` -> `Loop`
- `OperateCommand` -> `Operation`
- `DeployCommand` -> `Deployment`
- `read_key` -> `read`
- `ClaimsCommand` -> `Claims`
- `FrameCommand` -> `Frame`
- `TrailCommand` -> `Trail`
- `build_project` -> `scaffold`
- `add_validation_arguments` -> `validators`
- `ServeCommand` -> `Serve`

## `scmle.contracts.artifacts`

- `BundleSchema` -> `Interface`
- `pipeline_columns` -> `consumed`

## `scmle.contracts.capabilities`

- `ModelFamilyDeclaration` -> `Declaration`
- `register_model_family` -> `enroll`
- `resource_diagnostics` -> `audit`
- `ResourceAssumptions` -> `Resources`
- `UnsupportedCapabilityError` -> `UnsupportedError`
- `list_capabilities` -> `catalogue`

## `scmle.contracts.data`

- `check_findings` -> `vet`
- `FindingDisposition` -> `Disposition`
- `ModalityManifest` -> `Passport`
- `blocking_leaks` -> `blockers`
- `CurationFinding` -> `Finding`
- `FeaturePlan` -> `Blueprint`
- `unchecked_columns` -> `untested`
- `SourceMetadata` -> `Origin`
- `DatasetProfile` -> `Portrait`
- `screen_warning` -> `admonition`
- `LineageMetadata` -> `Ancestry`
- `derived_names` -> `engineered`
- `from_curation` -> `distill`
- `QualityObservation` -> `Observation`
- `PrivacyMetadata` -> `Confidentiality`
- `input_columns` -> `sourced`
- `columns_for` -> `pick`

## `scmle.contracts.evaluation`

- `validate_evidence` -> `vet`
- `validate_finite` -> `quantify`
- `check_open_unit_interval` -> `confine`
- `check_explanation_threshold` -> `qualify`
- `CalibrationMethod` -> `Procedure`
- `MetricDeclaration` -> `Declaration`
- `validate_fairness` -> `scope`
- `FairnessMethod` -> `Technique`
- `MetricGate` -> `Hurdle`
- `ExplanationAvailability` -> `Explicability`
- `FairnessGate` -> `Equity`
- `validate_metric_gates` -> `gatekeep`
- `DiagnosticAction` -> `Remedy`
- `SmallGroups` -> `Subgroups`
- `validate_release` -> `audit`
- `MetricDirection` -> `Orientation`
- `UnsupportedEvaluationPolicyError` -> `UnsupportedError`
- `DiagnosticGate` -> `Requirement`
- `UndeclaredEvaluationPolicyError` -> `UndeclaredError`
- `validate_uncertainty` -> `enforce`

## `scmle.contracts.events`

- `utc_timestamp` -> `stamp`

## `scmle.contracts.experiments`

- `TrialStatus` -> `Termination`
- `HistoricalRun` -> `Precedent`

## `scmle.contracts.explanations`

- `validate_fingerprint` -> `require`
- `validate_name` -> `require`
- `validate_parameters` -> `normalise`
- `validate_reason` -> `require`
- `validate_redacted_fields` -> `trim`
- `validate_uri` -> `screen`
- `validate_json_fields` -> `normalise`
- `validate_measurement_object` -> `require`
- `EvidenceLink` -> `Link`
- `validate_json_value` -> `sanitise`
- `DatasetSnapshot` -> `Snapshot`
- `validate_evidence_links` -> `linked`
- `FeatureGraphReference` -> `Lineage`
- `PrivacyDecision` -> `Clearance`

## `scmle.contracts.lineage`

- `topological_order_without_validation` -> `linearise`
- `path_exists` -> `reachable`

## `scmle.contracts.metrics`

- `FunctionMetric` -> `Formula`

## `scmle.contracts.modalities`

- `check_no_blank_values` -> `blanks`
- `UnsupportedModalityError` -> `UnsupportedError`
- `ExtensionModality` -> `Bespoke`
- `list_declarations` -> `catalog`
- `LifecycleStage` -> `Phase`
- `StageEvidence` -> `Proof`

## `scmle.contracts.observability`

- `InferenceEvent` -> `Inference`
- `SignalKind` -> `Indicator`
- `MetricSample` -> `Sample`

## `scmle.contracts.performance`

- `sample_count_violations` -> `tally`
- `relative_change` -> `rise`

## `scmle.contracts.qualification`

- `SetId` -> `Subset`
- `require_tuple` -> `tupled`

## `scmle.contracts.reliability`

- `FaultScenario` -> `Contingency`
- `production_beta` -> `prerelease`
- `record_evidence` -> `log`
- `VerificationStatus` -> `Verification`
- `validate_complete` -> `insist`
- `check_evidence_requirements` -> `require`
- `default_fault_injection_plans` -> `drills`

## `scmle.contracts.search`

- `SearchSpace` -> `Space`
- `FloatParameter` -> `Real`
- `IntParameter` -> `Integer`
- `ChoiceParameter` -> `Choice`

## `scmle.contracts.serving`

- `SchemaChangeError` -> `MismatchError`
- `ScoreRequest` -> `Inquiry`

## `scmle.contracts.signing`

- `key_from_environment` -> `lookup`
- `resolve_key` -> `keying`
- `sign_payload` -> `mac`

## `scmle.contracts.tasks`

- `series_node` -> `derive`
- `forecast_nodes` -> `featurize`
- `FrozenModel` -> `Schema`
- `check_structure` -> `verify`
- `expand_feature_delays` -> `lag`
- `check_validation_rules` -> `validate`
- `check_target_column_rules` -> `exclusive`
- `effective_strategies` -> `effective`
- `horizon_names` -> `horizons`
- `FeatureNode` -> `Node`
- `FeatureGraph` -> `Derivation`
- `fast_budget` -> `brief`
- `effective_search` -> `budgeted`

## `scmle.core.causal_claim`

- `load_dag` -> `unseal`
- `verified_attestors` -> `credit`

## `scmle.core.compiler`

- `WorkflowStage` -> `Node`

## `scmle.core.config`

- `load_sections` -> `overlay`

## `scmle.core.context`

- `add_outcome` -> `enter`
- `supported_tabular_capability` -> `advertise`
- `tabular_beta_capability_registry` -> `enrol`
- `resource_governor` -> `regulator`
- `fairness_options` -> `fairnesses`
- `persist_capability_observation` -> `observe`

## `scmle.core.decision_reports`

- `file_digests` -> `hashsums`

## `scmle.core.ingest_stage`

- `read_view` -> `load`
- `load_plan` -> `recipe`
- `rule_of` -> `decode`

## `scmle.core.ipc`

- `wait_for_helper` -> `rendezvous`
- `connect_to_parent` -> `attach`

## `scmle.core.limits`

- `kill_descendants` -> `reap`
- `memory_exceeded` -> `exceeds`
- `enforcement_text` -> `explain`
- `forkserver_environment` -> `preforked`
- `process_tree` -> `footprint`
- `child_main` -> `execute`
- `proc_table` -> `tabulate`
- `thread_limit` -> `threadcap`
- `trial_ceiling_seconds` -> `deadline`
- `TrialLimitError` -> `TrialError`
- `process_table` -> `pids`

## `scmle.core.orchestrator`

- `load_history` -> `recall`
- `apply_plan` -> `adopt`
- `load_checkpoints` -> `restore`
- `for_run_directory` -> `reload`

## `scmle.core.policies`

- `GateReview` -> `Review`

## `scmle.core.randomness`

- `validate_key` -> `vet`
- `name_words` -> `derive`

## `scmle.core.resource_observation`

- `observe_extras` -> `optionals`
- `observe_cpu_cores` -> `processors`
- `is_installed` -> `present`
- `observe_disk_gb` -> `freespace`

## `scmle.core.scheduler`

- `create_backend` -> `select`

## `scmle.core.stages`

- `must_stream` -> `overflows`
- `persist_source_snapshot` -> `enrol`
- `refuse_stale_resume` -> `forbid`
- `PendingLedger` -> `Escrow`
- `resolve_task` -> `infer`
- `check_role_columns` -> `vet`
- `profile_development` -> `survey`
- `record_curation` -> `curate`
- `assign_entity_groups` -> `regroup`
- `complete_claim_ledger` -> `conclude`
- `check_ingest_family` -> `audit`
- `write_registered_claims` -> `publish`
- `run_robustness` -> `stress`
- `assess_framing` -> `ground`
- `causal_runner` -> `hypothesise`
- `assess_identification` -> `identify`
- `apply_reweighing` -> `reweigh`
- `apply_charter_custody` -> `impound`
- `make_split` -> `divide`
- `attach_feature_graph` -> `graft`
- `selected_rule` -> `codify`
- `chartered_threshold` -> `freeze`
- `chartered_net_benefit` -> `appraise`
- `diagnostic_seconds` -> `ration`
- `selected_health` -> `diagnose`
- `mitigate_fairness` -> `mitigate`
- `stream_refit` -> `relearn`
- `streamed_locked_metrics` -> `tally`
- `mitigation_on_locked_rows` -> `corroborate`
- `self_train` -> `pseudolabel`
- `register_coverage_claim` -> `pledge`
- `provenance_record` -> `notarise`
- `sbom_record` -> `inventory`
- `conformal_calibration` -> `conformalise`
- `keep_cv_plus` -> `retain`
- `complete_held_ledger` -> `settle`
- `quantile_intervals` -> `bracket`
- `build_evidence_graph` -> `trace`
- `measure_coverage` -> `gauge`
- `chartered_rule` -> `governing`
- `pareto_report` -> `frontier`
- `synthesize_features` -> `synthesize`
- `build_plan` -> `devise`
- `reliability_plan_record` -> `persist`
- `capability_key` -> `requisition`
- `register_decision_files` -> `notarize`
- `PlanStage` -> `Planning`
- `declared_slice_columns` -> `slicers`
- `note_conformal_skipped` -> `waive`
- `write_decision_reports` -> `decide`
- `chartered_decision_model` -> `decisional`
- `add_quality_notes` -> `annotate`
- `entity_calibration_column` -> `grouping`
- `cv_plus_cap` -> `allowance`

## `scmle.core.state`

- `InvalidTransitionError` -> `TransitionError`
- `Tracker.emit` -> `Tracker.enter` (the entry hook of `Machine`, which
  `Tracker` now is)

## `scmle.data.admissibility.asof`

- `RowStatus` -> `Status`
- `AsOfAudit` -> `Audit`
- `classify_rows` -> `classify`
- `reconstruction_mismatch` -> `disagree`

## `scmle.data.admissibility.attestations`

- `LeakageAttestation` -> `Affidavit`

## `scmle.data.admissibility.dag`

- `require_nodes` -> `require`
- `children_map` -> `successors`
- `parents_map` -> `ancestry`
- `backdoor_valid` -> `adjusts`

## `scmle.data.admissibility.independence`

- `is_discrete` -> `nominal`
- `CIKind` -> `Procedure`
- `implied_statements` -> `entail`
- `CITest` -> `Independence`
- `partial_correlation` -> `correlate`

## `scmle.data.admissibility.leakage`

- `SkillTest` -> `Skill`
- `decision_for` -> `decide`
- `ConditionalTest` -> `Conditional`
- `MissingnessTest` -> `Missingness`
- `FeatureAssessment` -> `Assessment`
- `assess_feature` -> `assess`
- `skill_of` -> `predictiveness`
- `skill_test` -> `probe`
- `cross_fit_skill` -> `crossfit`
- `within_strata` -> `scramble`
- `bootstrap_skill` -> `rescore`
- `conditional_test` -> `condition`
- `make_splits` -> `carve`
- `permutation_p` -> `significance`
- `binned_target` -> `bucket`
- `binary_auc` -> `auc`
- `enough_rows` -> `sufficient`

## `scmle.data.admissibility.provenance`

- `is_known` -> `given`
- `WrittenAt` -> `Stamp`
- `valid_on` -> `effective`
- `AsOfKind` -> `Cutoff`
- `AsOfSource` -> `Provenance`
- `AsOf` -> `Lead`
- `LogCheck` -> `Reconstruction`

## `scmle.data.admissibility.qualify`

- `causal_admissibility` -> `admit`
- `LoadedStore` -> `Shelf`
- `finding_check` -> `screened`
- `attestation_check` -> `waiver`

## `scmle.data.admissibility.reconciliation`

- `reconcile_item` -> `settle`

## `scmle.data.admissibility.rules`

- `timing_failure` -> `diagnose`
- `gate_of` -> `gate`
- `FieldDecision` -> `Decision`
- `decide_timing` -> `clock`
- `decide_predictive` -> `forecastable`
- `decide_causal` -> `adjudicate`

## `scmle.data.admissibility.screen`

- `bootstrap_v` -> `resample`
- `empty_report` -> `abstain`
- `build_problem` -> `encode`
- `limit_report` -> `halt`
- `finding_bound` -> `floor`
- `auc_rows` -> `aucs`
- `missingness_statistic` -> `cramer`
- `work_cap` -> `allowance`
- `strata_of` -> `stratify`
- `batch_permutations` -> `permute`
- `observed_predictions` -> `predict`
- `purity_bound` -> `dominance`
- `ceilings_of` -> `caps`
- `fold_splits` -> `crossfit`
- `missingness_hypotheses` -> `hypothesize`
- `required_permutations` -> `resamples`
- `sample_skill` -> `replicate`
- `scan_frame` -> `scan`
- `chi_square_rows` -> `chisquare`
- `fold_concordance` -> `concordance`
- `shipped_store` -> `bundled`

## `scmle.data.catalog`

- `frame_shape` -> `measure`
- `canonical_scalar` -> `normalise`
- `frame_for_array` -> `tabulate`
- `normalize_uri` -> `normalize`
- `schema_for_frame` -> `describe`
- `MissingnessSummary` -> `Missingness`
- `missingness_for_frame` -> `tally`
- `DuplicateSummary` -> `Duplication`
- `frame_for_data` -> `coerce`
- `duplicates_for_frame` -> `dedupe`
- `content_dict` -> `contents`
- `LabelSummary` -> `Labeling`
- `frame_for_other` -> `fallback`
- `label_for_frame` -> `summarize`
- `is_sequence_value` -> `sequential`
- `canonical_value` -> `canonicalize`
- `observe_data` -> `examine`

## `scmle.data.charter.causal`

- `check_assumption` -> `vet`
- `check_attestors` -> `reconcile`
- `covariates_of` -> `adjusters`
- `NegativeControl` -> `Control`

## `scmle.data.charter.contracts`

- `check_decision_map` -> `cover`
- `IntercurrentEvent` -> `Event`
- `read_charter` -> `peek`
- `DecisionRow` -> `Trigger`
- `charter_from_record` -> `parse`

## `scmle.data.charter.decision`

- `positive_number` -> `check`
- `DecisionLayer` -> `Layer`
- `DecisionModel` -> `Policy`
- `FairnessConstraint` -> `Constraint`
- `RolloutPlan` -> `Experiment`

## `scmle.data.charter.feasibility`

- `power_mean` -> `detectability`
- `check_k` -> `countable`
- `mde_correlation` -> `resolution`
- `wilson_half_width` -> `halfwidth`

## `scmle.data.charter.ingest`

- `EntityField` -> `Attribute`
- `EntityPass` -> `Pass`
- `ColumnTotal` -> `Total`
- `non_negative` -> `nonnegative`

## `scmle.data.charter.sealing`

- `check_amendment` -> `permit`
- `VerifiedCharter` -> `Verified`
- `write_charter` -> `inscribe`

## `scmle.data.curation.embedding`

- `TextEmbedder` -> `Embedder`

## `scmle.data.curation.preprocessing`

- `split_flagged` -> `partition`
- `split_high_cardinality` -> `isolate`
- `with_weights` -> `weigh`
- `build_front_end` -> `frontend`
- `preprocessing_steps` -> `preprocess`
- `wrap_estimator` -> `wrap`
- `monotonic_signs` -> `monotonicity`
- `build_pipeline` -> `instantiate`
- `monotonic_layout_problem` -> `misalignment`

## `scmle.data.curation.selection`

- `FeatureConstructor` -> `Constructor`

## `scmle.data.curation.transformers`

- `TextVectorizer` -> `Vectorizer`

## `scmle.data.custody.carve`

- `restrict_folds` -> `restrict`
- `unit_labels` -> `unitize`
- `pick_units` -> `pick`
- `check_inputs` -> `validate`
- `pick_blocks` -> `choose`
- `carve_confirmation` -> `divide`
- `close_over_units` -> `enclose`
- `derived_seed` -> `derive`
- `embargo_mask` -> `quarantine`
- `acf_embargo` -> `acf`
- `link_equal_codes` -> `link`

## `scmle.data.custody.manifest`

- `load_manifest` -> `restore`
- `set_ids` -> `rowids`

## `scmle.data.custody.merkle`

- `row_hashes` -> `fingerprints`
- `frame_root` -> `merkleize`

## `scmle.data.custody.pipeline`

- `empty_carve` -> `forgo`
- `apply_custody` -> `sequester`
- `minority_rows` -> `scarce`
- `classes_complete` -> `complete`
- `measured_embargo` -> `gap`

## `scmle.data.custody.sealed`

- `ExplorationView` -> `View`
- `entry_hash` -> `hashed`
- `entry_mac` -> `authenticate`
- `OpenLog` -> `Journal`
- `SealedSet` -> `Locker`

## `scmle.data.detectors.certificates`

- `DefectOutcome` -> `Outcome`
- `StaleCertificateError` -> `StaleError`
- `GateStatus` -> `Authority`
- `mark_gating` -> `authorise`
- `docstring_lines` -> `documentation`

## `scmle.data.detectors.duplicates`

- `assess_duplicates` -> `assess`
- `exact_flags` -> `verbatim`

## `scmle.data.detectors.labels`

- `NoiseRate` -> `Rate`
- `mean_margins` -> `integrate`
- `noise_rate` -> `noisiness`
- `class_thresholds` -> `cutoffs`
- `hoeffding_bound` -> `hoeffding`
- `confident_assignment` -> `assign`
- `confident_learning_flags` -> `mislabeled`
- `margin_flags` -> `margins`
- `ppi_mean` -> `ppi`

## `scmle.data.detectors.missingness`

- `row_patterns` -> `group`
- `expect_block` -> `expect`
- `little_statistic` -> `measure`
- `oof_linear_scores` -> `crossfit`
- `TippingPoint` -> `Sensitivity`
- `auc_from_ranks` -> `ranksum`
- `imputation_errors` -> `benchmark`
- `numeric_columns` -> `numerics`
- `assess_mechanism` -> `investigate`
- `em_normal` -> `em`
- `fold_imputers` -> `imputers`

## `scmle.data.detectors.outliers`

- `error_flags` -> `misrecorded`

## `scmle.data.detectors.sentinels`

- `SentinelFinding` -> `Suspect`
- `numeric_spikes` -> `spot`
- `text_findings` -> `scour`
- `sentinel_mask` -> `coded`
- `recode_missing` -> `nullify`
- `sentinel_rows` -> `placeholders`
- `grid_spacing` -> `pitch`
- `expected_share` -> `expect`
- `find_sentinels` -> `hunt`

## `scmle.data.framing.baseline`

- `profile_on_exploration` -> `gauge`
- `rule_digest` -> `fingerprint`
- `ClusterTest` -> `Clustered`
- `paired_difference` -> `advantage`
- `cluster_test` -> `ttest`

## `scmle.data.framing.claim`

- `freeze_rule` -> `solidify`

## `scmle.data.framing.costs`

- `CostSource` -> `Basis`
- `unverified_entries` -> `unreviewed`
- `DominatedActionError` -> `DominatedError`
- `DecisionCostModel` -> `Tariff`
- `net_benefit_curve` -> `benefits`
- `binary_vector` -> `dichotomous`

## `scmle.data.framing.draft`

- `column_refusal` -> `mismatch`
- `consult_sampler` -> `consult`
- `SourceDescription` -> `Offer`
- `baseline_and_questions` -> `interview`
- `DataCheck` -> `Probe`
- `write_artifacts` -> `emit`
- `deterministic_slots` -> `prefill`
- `link_report` -> `linkage`
- `check_draft` -> `vet`
- `draft_hash` -> `sha`

## `scmle.data.framing.feasibility`

- `BaselineFeasibility` -> `Verdict`

## `scmle.data.framing.provenance`

- `FieldSource` -> `Filling`

## `scmle.data.framing.questions`

- `HumanQuestion` -> `Question`
- `gain_sign_verdict` -> `judge`

## `scmle.data.framing.refusal`

- `population_ids` -> `members`
- `clopper_pearson_upper` -> `ceiling`
- `SlotSampler` -> `Sampler`
- `prompt_for` -> `instruct`
- `ReplaySampler` -> `Replayer`

## `scmle.data.identification.aipw`

- `overlap_report` -> `propensities`
- `make_learners` -> `spawn`
- `fit_nuisances` -> `prefit`
- `weighted_smd` -> `imbalance`

## `scmle.data.identification.battery`

- `wald_test` -> `wald`

## `scmle.data.identification.certified`

- `subgroup_method_hash` -> `fingerprint`
- `certified_gates` -> `certificated`

## `scmle.data.identification.did`

- `pretrend_p_value` -> `pretest`
- `max_pre_event_change` -> `pretrend`
- `wide_panel` -> `widen`
- `event_arms` -> `arms`
- `event_covariance` -> `vcov`
- `overall_att` -> `aggregate`

## `scmle.data.identification.iv`

- `exclusion_bound` -> `exclude`

## `scmle.data.identification.overid`

- `two_stage` -> `estimate`

## `scmle.data.identification.rd`

- `cv_bandwidth` -> `crossvalidate`
- `chosen_bandwidth` -> `choose`
- `local_fit` -> `polyfit`

## `scmle.data.identification.run`

- `IvEstimator` -> `Instrument`
- `balance_columns` -> `pretreatment`
- `sensitivity_of` -> `fragility`
- `wald_from` -> `waldify`
- `SynthEstimator` -> `Synth`
- `closing_notes` -> `caveats`
- `BackdoorEstimator` -> `Backdoor`
- `refusal_outcome` -> `refuse`
- `subgroup_report` -> `stratify`
- `needed_assumptions` -> `prerequisites`
- `DidEstimator` -> `DiD`
- `label_subgroups` -> `certify`

## `scmle.data.identification.select`

- `check_adjustment` -> `verify`

## `scmle.data.identification.sensitivity`

- `OlsFit` -> `Regression`
- `robustness_value` -> `rvalue`
- `bias_bound` -> `ceiling`
- `evalue_interval` -> `evalues`
- `adjusted_interval` -> `robustify`
- `benchmark_strength` -> `calibrate`
- `partial_r2` -> `rsquared`
- `ols_fit` -> `regress`

## `scmle.data.identification.synth`

- `min_donors` -> `quorum`
- `fit_weights` -> `weigh`

## `scmle.data.identification.tier`

- `tier_conditions` -> `assess`
- `design_shortfalls` -> `shortfalls`

## `scmle.data.ingest.asof_view`

- `KnownTime` -> `Timing`
- `AsOfView` -> `View`
- `NoAsOfRuleError` -> `HistoryError`

## `scmle.data.ingest.budget`

- `StopBoundary` -> `Stop`

## `scmle.data.ingest.declared`

- `source_totals` -> `compare`
- `key_checksum` -> `sha`

## `scmle.data.ingest.entities`

- `fit_em` -> `em`
- `measure_quality` -> `grade`
- `BandEstimate` -> `Band`
- `geometric_bands` -> `stratify`
- `jaro_winkler` -> `jarowinkler`
- `lowest_weight` -> `weakest`
- `candidate_pairs` -> `pairing`
- `thresholds_from_bands` -> `cutoffs`

## `scmle.data.ingest.grain`

- `bound_ok` -> `feasible`
- `match_columns` -> `align`
- `name_tokens` -> `tokenize`
- `scan_single_columns` -> `sweep`
- `subset_verdict` -> `shrink`
- `unit_components` -> `grains`
- `level_candidates` -> `layer`
- `KeyCandidate` -> `Candidate`
- `key_like` -> `identifies`
- `measure_level` -> `levels`
- `KeyScan` -> `Scan`
- `infer_keys` -> `keysearch`

## `scmle.data.ingest.joins`

- `distinct_of` -> `count`
- `kinds_match` -> `match`
- `measure_link` -> `measure`
- `resolve_competition` -> `arbitrate`
- `name_supports` -> `corroborated`
- `single_column_pairs` -> `couple`
- `DeclaredKey` -> `Reference`
- `JoinGraph` -> `Joins`

## `scmle.data.ingest.plan`

- `write_artifact` -> `persist`
- `infer_grain` -> `infer`
- `discover_joins` -> `link`
- `sqlite_factory` -> `opener`
- `declared_from_json` -> `declarations`

## `scmle.data.ingest.profile`

- `ConsistentRead` -> `Reading`
- `SqlSource` -> `Sql`
- `TornReadError` -> `TornError`
- `value_kind` -> `classify`
- `has_total_order` -> `deterministic`
- `ColumnProfile` -> `Aggregates`
- `read_once` -> `slurp`
- `TableProfile` -> `Census`
- `consistent_read` -> `untorn`
- `profile_table` -> `survey`
- `quote_all` -> `quoting`

## `scmle.data.ingest.reconcile`

- `ExtractReconciliation` -> `Report`
- `reconcile_extract` -> `crosscheck`
- `JoinCheck` -> `Cardinality`
- `FeatureTotal` -> `Sum`

## `scmle.data.ingest.synthesize`

- `candidate_columns` -> `sift`
- `reduce_numeric` -> `aggregate`
- `FeatureSet` -> `Selection`
- `window_label` -> `caption`
- `feature_provenance` -> `lineage`
- `aggregate_features` -> `roll`
- `register_family` -> `enlist`
- `target_frame` -> `outcomes`
- `reduce_rows` -> `fold`

## `scmle.data.ledger.bivariate`

- `complete_pairs` -> `prune`

## `scmle.data.ledger.budget`

- `discount_weight` -> `gammas`
- `DetectorTolerance` -> `Tolerance`
- `assign_experiment` -> `enroll`
- `BudgetExhaustedError` -> `ExhaustedError`
- `split_budget` -> `apportion`

## `scmle.data.ledger.confirm`

- `EventLog` -> `Log`
- `unverified_claims` -> `disclaim`
- `withdrawn_claims` -> `withdraw`
- `run_confirmation` -> `verify`
- `open_and_test` -> `unseal`
- `family_block` -> `block`
- `failure_reason` -> `phrase`
- `ClaimRun` -> `Output`
- `head_of` -> `tip`
- `ClaimRunner` -> `Docket`
- `merge_runners` -> `merge`
- `ConfirmationSource` -> `Source`
- `RegisteredClaim` -> `Commitment`
- `log_selection` -> `preregister`

## `scmle.data.ledger.controls`

- `shuffle_columns` -> `scramble`
- `shuffle_blocks` -> `jumble`
- `percentile_interval` -> `bracket`
- `permuted_target_control` -> `placebo`

## `scmle.data.ledger.explore`

- `plan_exploration` -> `hypothesize`
- `count_discoveries` -> `tally`

## `scmle.data.ledger.governed`

- `GovernedRun` -> `Governance`
- `explore_governed` -> `scout`
- `confirm_explored` -> `finalise`

## `scmle.data.ledger.ledger`

- `SurvivorSet` -> `Selection`
- `survivors_hash` -> `fingerprint`
- `record_not_tested` -> `abstain`
- `commit_result` -> `settle`
- `apply_confirmation` -> `conclude`
- `check_calibration` -> `audit`
- `register_claim` -> `enroll`
- `apply_control` -> `benchmark`
- `require_registered` -> `pending`
- `apply_diagnostic` -> `diagnose`
- `record_control` -> `negatives`
- `require_rule` -> `tester`
- `require_unfrozen` -> `guard`
- `apply_claim` -> `lodge`
- `apply_register` -> `enrol`
- `apply_survivors` -> `survive`

## `scmle.data.ledger.multiplicity`

- `step_up` -> `monotone`
- `harmonic_exact` -> `harmonics`

## `scmle.data.ledger.online_fdr`

- `RuleInvariantError` -> `InvariantError`
- `require_p` -> `read`
- `RuleConfig` -> `Settings`
- `exact_alpha` -> `rational`
- `ELond` -> `Lond`
- `LordPlusPlus` -> `Lord`

## `scmle.data.modalities.audio`

- `wav_metadata` -> `parse`
- `wav_signal_features` -> `extract`
- `AudioValidationError` -> `ValidationError`
- `AudioDependencyError` -> `DecoderError`
- `TranscriptSegment` -> `Segment`
- `wav_pcm_values` -> `pcm`

## `scmle.data.modalities.curation`

- `check_governance` -> `govern`
- `build_finding` -> `flaw`
- `check_card_text` -> `proofread`
- `normalized_curation` -> `roundtrip`
- `check_split_fractions` -> `proportions`
- `partition_group_ids` -> `allocate`

## `scmle.data.modalities.document`

- `collect_quality_findings` -> `inspect`
- `collect_risk_findings` -> `assess`
- `format_for` -> `sniff`
- `read_pdf` -> `extract`
- `default_document_id` -> `fingerprint`
- `language_heuristic` -> `detect`
- `provenance_for_content` -> `segment`
- `document_finding` -> `flaw`
- `DocumentValidationError` -> `DocumentError`
- `DocumentDependencyError` -> `DependencyError`
- `sensitive_summary` -> `sensitivity`
- `sensitive_matches` -> `pii`
- `decode_utf8` -> `unicode`
- `label_key` -> `bucketize`
- `read_layout` -> `overlay`

## `scmle.data.modalities.geospatial`

- `check_digest` -> `verify`
- `validate_coordinates` -> `flatten`
- `geometry_coordinates` -> `unpack`
- `moran_statistic` -> `autocorrelate`
- `masked_coordinates` -> `overwrite`
- `masked_geometry` -> `mask`
- `SpatialJoin` -> `Join`
- `SpatialBoundaryLeakage` -> `Leakage`
- `SpatialSplit` -> `Partition`
- `SpatialAutocorrelation` -> `Autocorrelation`
- `spatial_neighbors` -> `connect`
- `check_join_request` -> `vet`
- `moran_values` -> `collect`
- `spatial_block_envelopes` -> `envelop`
- `block_for` -> `locate`
- `check_nodata` -> `normalize`
- `GeospatialValidationError` -> `GeometryError`
- `RasterSample` -> `Tile`
- `GeospatialTemporalError` -> `TemporalError`
- `boundary_leakage` -> `straddle`
- `mask_geometry_axis` -> `substitute`
- `masked_geometry_axis` -> `substituted`
- `split_spatial` -> `tile`
- `GeoFeature` -> `Placemark`
- `block_ids` -> `tiles`
- `SpatialJoinMatch` -> `Match`
- `pixel_window_bounds` -> `extent`
- `evaluate_predicate` -> `probe`

## `scmle.data.modalities.graph`

- `GraphTemporalError` -> `TemporalError`
- `canonical_event_time` -> `normalize`
- `PreparedFeatures` -> `Features`
- `edge_key` -> `canonicalize`
- `edge_key_counts` -> `tally`
- `GraphInputError` -> `ParseError`
- `read_edges` -> `edgelist`
- `GraphValidationError` -> `ValidationError`
- `edges_from_records` -> `link`
- `node_partitions` -> `divisions`
- `profile_nodes` -> `census`
- `NodeProfile` -> `Degrees`
- `inductive_node_split` -> `induct`
- `from_edges` -> `connect`
- `EdgeProfile` -> `Connectivity`
- `structural_degrees` -> `valence`
- `InductiveNodeSplit` -> `Partition`
- `feature_values` -> `featurize`
- `require_valid` -> `ensure`

## `scmle.data.modalities.image`

- `perceptual_hash` -> `fingerprint`
- `validate_limits` -> `validate`
- `check_dimensions` -> `bounds`
- `neighbor_components` -> `islands`
- `prepare_tabular_features` -> `flatten`
- `validate_feature_options` -> `configure`
- `ImageDependencyError` -> `DependencyError`
- `image_content_hash` -> `imprint`
- `require_pillow` -> `pillow`

## `scmle.data.modalities.video`

- `prepare_frame_features` -> `summarize`
- `frame_indices_for` -> `stride`
- `VideoValidationError` -> `VideoError`
- `synchronization_status` -> `synchrony`
- `prepare_metadata_features` -> `numerize`

## `scmle.data.profiling.label_noise`

- `LabelNoise` -> `Noise`
- `find_label_noise` -> `contradict`
- `assess_label_noise` -> `inspect`

## `scmle.data.profiling.missingness`

- `MissingnessFinding` -> `Finding`
- `class_association` -> `chisquare`
- `value_association` -> `mannwhitney`

## `scmle.data.profiling.profiler`

- `summarize_target` -> `summarize`
- `role_columns` -> `exclude`
- `inspect_columns` -> `inspect`
- `datetime_nodes` -> `derive`
- `describe_associations` -> `describe`
- `column_exclusion_reason` -> `disqualify`
- `balance_findings` -> `balance`
- `duplicate_findings` -> `dupes`

## `scmle.data.profiling.representativeness`

- `ColumnGap` -> `Gap`
- `column_gap` -> `contrast`
- `compare_to_reference` -> `distinguish`

## `scmle.data.readers.connectors`

- `ObjectPayload` -> `Payload`
- `bind_content` -> `seal`
- `retrieve_schema` -> `introspect`
- `retrieve_token` -> `fingerprint`
- `retrieve_rows` -> `fetch`
- `schema_from_description` -> `translate`
- `skip_rows` -> `skip`
- `close_resources` -> `release`
- `validate_schema` -> `vet`
- `load_frame` -> `load`
- `decode_object` -> `deserialize`
- `object_size` -> `measure`
- `read_record_lines` -> `scan`
- `decode_records` -> `interpret`
- `json_type_name` -> `classify`
- `LocalFileConnector` -> `Filesystem`
- `RowBatch` -> `Page`
- `canonical_source_uri` -> `canonicalize`
- `cursor_for` -> `bookmark`
- `execute_with_retries` -> `persevere`
- `decode_cursor` -> `unwrap`
- `refuse_writes` -> `readonly`
- `WarehouseConnector` -> `Lakehouse`
- `SourceCheckpoint` -> `Bookmark`
- `digest_rows` -> `feed`
- `read_tabular_bytes` -> `unpack`
- `UnsupportedUriSchemeError` -> `SchemeError`
- `SourceColumn` -> `Field`
- `SourceConnector` -> `Adapter`
- `ObjectStoreConnector` -> `Bucket`
- `RetryBudget` -> `Retries`
- `SourceSchema` -> `Columns`
- `file_content_sha256` -> `checksum`

## `scmle.data.readers.incremental`

- `EventSource` -> `Source`
- `EventStreamSource` -> `Stream`
- `LateData` -> `Lateness`
- `EventCheckpoint` -> `Checkpoint`
- `IngestionLedger` -> `Ledger`
- `EventBatch` -> `Batch`
- `EventConsumer` -> `Ingestor`
- `EventCommitReceipt` -> `Ack`

## `scmle.data.readers.interchange`

- `is_tabular` -> `tablelike`

## `scmle.data.readers.registry`

- `SchemaCompatibility` -> `Compatibility`
- `SourceSnapshot` -> `Observation`
- `SourceRegistry` -> `Sources`
- `SourceRegistryStore` -> `Registry`
- `from_manifest` -> `restore`

## `scmle.data.readers.streaming`

- `watermark_value` -> `advance`
- `CommitReceipt` -> `Receipt`
- `JsonLinesChunks` -> `Ndjson`
- `keep_smallest` -> `retain`
- `ChunkSource` -> `Feed`
- `CsvChunks` -> `Csv`
- `SinkCommitReceipt` -> `Voucher`
- `source_for` -> `locate`
- `validate_batch` -> `validate`
- `TransactionalSink` -> `Sink`
- `validate_acknowledgement` -> `vouch`
- `CommitEvidence` -> `Commitment`
- `sample_caps` -> `budgets`
- `sample_pass` -> `sweep`
- `ParquetChunks` -> `Chunked`
- `estimated_bytes` -> `footprint`

## `scmle.data.readers.tabular`

- `CsvReader` -> `Csv`
- `JsonReader` -> `Json`
- `JsonLinesReader` -> `Jsonl`
- `ExcelReader` -> `Excel`
- `ParquetReader` -> `Parquet`
- `FeatherReader` -> `Feather`
- `TsvReader` -> `Tsv`
- `reader_for` -> `pick`
- `uri_semantics` -> `semantic`
- `DatasetLoader` -> `Loader`
- `snapshot_identity` -> `identify`
- `build_manifest` -> `manifested`
- `replace_infinities` -> `sanitize`
- `canonical_uri` -> `canonicalize`
- `supported_suffixes` -> `extensions`

## `scmle.data.robustness.coverage`

- `LevelCoverage` -> `Cell`
- `subgroup_coverage` -> `represent`

## `scmle.data.robustness.forward`

- `ForwardFinding` -> `Finding`
- `evaluate_finding` -> `evaluate`
- `ForwardCheck` -> `Forward`
- `label_for` -> `verdict`

## `scmle.data.robustness.html_report`

- `stability_section` -> `section`

## `scmle.data.robustness.multiverse`

- `GridRun` -> `Sweep`
- `tier_after_declaration` -> `downgrade`
- `enumerate_grid` -> `universe`
- `ResultCache` -> `Memo`

## `scmle.data.robustness.prefilter`

- `feature_checks` -> `shifts`
- `diagnostic_rows` -> `gather`
- `StabilityStage` -> `Prefilter`

## `scmle.data.robustness.report`

- `validate_stability` -> `conform`

## `scmle.data.robustness.shift`

- `check_pair` -> `align`
- `FeatureShift` -> `Drift`
- `categorical_test` -> `contrast`
- `median_bandwidth` -> `sigma`
- `gaussian_kernel` -> `gaussian`
- `auc_delong` -> `delong`
- `mmd_statistics` -> `mmds`
- `pooled_codes` -> `pool`
- `holdout_split` -> `holdout`
- `feature_tests` -> `compare`

## `scmle.data.robustness.stability`

- `estimate_spec` -> `estimate`
- `CurveTest` -> `Curve`
- `curve_statistics` -> `summarize`
- `rank_effect` -> `rankcorr`
- `SpecEffect` -> `Variant`
- `curve_test` -> `specify`
- `applicable_choices` -> `actionable`

## `scmle.data.splitting.duplicates`

- `fold_of_held_rows` -> `locate`
- `keep_together` -> `cohere`

## `scmle.data.splitting.inner_cv`

- `StructuredKFold` -> `Splitter`

## `scmle.data.splitting.splitters`

- `to_ids` -> `tuplify`
- `require_rows_per_class` -> `require`
- `MultilabelStratifiedSplit` -> `Multilabel`
- `label_matrix` -> `stack`
- `PresetSplit` -> `Preset`
- `keep_duplicates_together` -> `gather`
- `LockedTestSet` -> `Lockbox`
- `resolve_strategy_name` -> `scheme`

## `scmle.data.store.conformance`

- `check_head_matches_get` -> `headcheck`
- `check_pagination` -> `paginate`

## `scmle.data.store.objectstore`

- `check_key` -> `validate`
- `meta_of` -> `describe`
- `create_exclusive` -> `claim`
- `NotFoundError` -> `AbsentError`
- `is_temporary` -> `partial`
- `AlreadyExistsError` -> `ExistsError`
- `refused_as_existing` -> `occupied`
- `unlink_tolerantly` -> `discard`
- `path_of` -> `locate`
- `sha256_of` -> `checksum`

## `scmle.data.store.processing`

- `run_locked` -> `sweep`
- `require_match` -> `matches`
- `CheckpointCorruptError` -> `CorruptError`
- `ChangedInputError` -> `ChangedError`
- `ConcurrentRunError` -> `LockError`

## `scmle.data.store.quality`

- `dataset_finding` -> `judge`
- `row_finding` -> `pinpoint`
- `marker_key` -> `locate`
- `NoNullsCheck` -> `Complete`
- `AllowedValuesCheck` -> `Membership`
- `FreshnessCheck` -> `Freshness`

## `scmle.data.store.snapshot`

- `observed_schema` -> `dtypes`

## `scmle.data.validation.columns`

- `usable_rows` -> `align`
- `encoded_with` -> `encode`
- `NumericKind` -> `Quantitative`
- `to_finite` -> `scrub`
- `to_text` -> `stringify`
- `CategoricalKind` -> `Categorical`
- `purity_association` -> `determinacy`
- `threshold_association` -> `stump`
- `ColumnKind` -> `Family`

## `scmle.data.validation.target`

- `is_numeric_target` -> `quantitative`

## `scmle.decision.anytime`

- `rescaled_null` -> `orient`
- `bet_grid` -> `bets`
- `running_center` -> `centers`
- `log_wealth` -> `grow`
- `centered_stream` -> `deviations`
- `centered_paths` -> `recentre`
- `EProcess` -> `Martingale`
- `difference_stream` -> `contrasts`
- `positive_level` -> `fractional`
- `bound_stream` -> `clamped`

## `scmle.decision.constraints`

- `SatisfactionTest` -> `Satisfaction`
- `largest_gap` -> `spread`
- `GroupThresholds` -> `Thresholds`
- `InfeasibleConstraintsError` -> `InfeasibleError`
- `rate_tables` -> `tabulate`
- `fit_group_thresholds` -> `equalize`
- `satisfaction_test` -> `satisfy`
- `price_of_constraint` -> `toll`

## `scmle.decision.design`

- `srm_rejects` -> `srm`
- `simulate_stopping` -> `simulate`
- `srm_p_value` -> `mismatch`

## `scmle.decision.netbenefit`

- `NetBenefit` -> `Benefit`
- `net_benefit_band` -> `lowerband`
- `SecondEvaluationError` -> `RepeatError`
- `resample_means` -> `redraw`
- `useful_span` -> `stretch`

## `scmle.decision.ope`

- `ValueEstimate` -> `Estimate`
- `EffectThreshold` -> `Cutoff`
- `difference_value` -> `contrast`
- `fit_outcome_model` -> `regress`
- `LoggedBandit` -> `Bandits`
- `fit_threshold_policy` -> `tune`
- `support_violations` -> `unsupported`
- `mean_interval` -> `wald`
- `estimate_value` -> `evaluate`

## `scmle.decision.rollout`

- `DecisionLog` -> `Journal`
- `RollbackMonitor` -> `Watchdog`

## `scmle.decision.threshold`

- `CalibrationCheck` -> `Calibration`
- `ThresholdDecision` -> `Thresholding`
- `bayes_threshold` -> `breakeven`
- `probabilities_and_labels` -> `pair`
- `stable_span` -> `span`
- `calibration_check` -> `hosmer`
- `choose_threshold` -> `operate`
- `fit_recalibrator` -> `calibrator`
- `raw_threshold` -> `uncalibrated`
- `cross_fitted` -> `crossfit`

## `scmle.deploy.attest`

- `verify_document` -> `authenticate`
- `verify_image` -> `vouch`
- `read_document` -> `parse`
- `write_provenance` -> `stamp`
- `material_problems` -> `discrepancies`
- `sign_statement` -> `envelope`
- `write_image_attestation` -> `bind`

## `scmle.deploy.base_image`

- `fetch_registry_digest` -> `query`
- `split_image` -> `decompose`
- `read_lock` -> `peruse`

## `scmle.deploy.contract`

- `secret_problems` -> `mounts`
- `isolation_problems` -> `diff`
- `check_config_entries` -> `nonsecret`
- `require_name` -> `simple`
- `check_production_rules` -> `harden`
- `identity_problems` -> `divergences`

## `scmle.deploy.demo`

- `start_service` -> `launch`
- `install_bearer` -> `authenticate`
- `stop_service` -> `halt`
- `predict_checks` -> `compare`
- `corrupted_and_unsigned_stay_unready` -> `tamper`
- `rollback_drill` -> `rollback`
- `drill_steps` -> `drill`
- `measure_latency` -> `measure`
- `push_metrics` -> `push`
- `round_trip_object_store` -> `mirror`
- `check_golden_parity` -> `corroborate`
- `verify_remote` -> `verify`
- `approval_for` -> `sanction`
- `download_folder` -> `download`
- `get_json` -> `retrieve`
- `records_of` -> `serialize`
- `process_memory_mb` -> `footprint`
- `fail_not_ready` -> `unready`
- `wait_ready` -> `settle`
- `free_port` -> `unused`
- `measure_and_ship_metrics` -> `instrument`
- `upload_folder` -> `sync`

## `scmle.deploy.gate`

- `model_problems` -> `veto`
- `staging_problems` -> `audit`
- `admit_problems` -> `objections`
- `runtime_problems` -> `absences`

## `scmle.deploy.livetests`

- `check_health` -> `probe`
- `check_schema` -> `inspect`
- `check_security` -> `breach`
- `check_inference` -> `infer`
- `NoRedirect` -> `Stopper`

## `scmle.deploy.lockfile`

- `runtime_closure` -> `transitive`
- `marker_applies` -> `applies`

## `scmle.deploy.mocks`

- `server_file` -> `append`
- `put_object` -> `deposit`
- `safe_key` -> `sanitize`
- `MockServer` -> `Stub`
- `post_metrics` -> `transmit`
- `ObjectStoreResponder` -> `Handler`
- `MetricsSinkResponder` -> `Sink`

## `scmle.deploy.observation`

- `share_of` -> `portion`

## `scmle.deploy.release`

- `approval_from_dict` -> `revive`
- `scan_result` -> `triage`
- `load_candidate` -> `gather`

## `scmle.deploy.runtime`

- `signal_settings` -> `cadence`
- `emit_signals` -> `emit`
- `signal_loop` -> `pulse`
- `make_loader` -> `prime`

## `scmle.deploy.verify`

- `verify_service` -> `inspect`

## `scmle.deploy.vuln_gate`

- `active_entries` -> `prune`
- `parse_trivy` -> `parse`
- `parse_pip_audit` -> `advisories`

## `scmle.durability`

- `replace_file` -> `swap`
- `path_lock` -> `latch`
- `sync_file` -> `sync`

## `scmle.evaluation.backtest`

- `per_step_errors` -> `score`

## `scmle.evaluation.balance`

- `balance_test` -> `randomisation`

## `scmle.evaluation.concordance`

- `concordance_index` -> `harrell`
- `ConcordanceMetric` -> `Cindex`

## `scmle.evaluation.conformal`

- `finite_sample_quantile` -> `cutoff`
- `for_classification` -> `classify`
- `cv_plus_bounds` -> `cvplus`
- `thin_classes` -> `scarce`
- `one_row_per_entity` -> `representatives`

## `scmle.evaluation.coverage`

- `coverage_tier` -> `grade`
- `holm_rejections` -> `stepdown`
- `undercoverage_p_value` -> `deficit`
- `coverage_summary` -> `summarise`
- `slice_flag` -> `undercovered`
- `class_coverage` -> `classwise`

## `scmle.evaluation.coverage_confirm`

- `evaluate_document` -> `assess`
- `primary_choice` -> `principal`
- `registration_body` -> `prefreeze`
- `floor_p_value` -> `shortfall`
- `inside_of` -> `held`

## `scmle.evaluation.coverage_run`

- `regression_reports` -> `regressions`
- `classification_reports` -> `classwise`

## `scmle.evaluation.coverage_slices`

- `flag_method_hash` -> `fingerprint`
- `labels_for` -> `bucket`

## `scmle.evaluation.cv_plus`

- `ScorePlan` -> `Plan`
- `partition_folds` -> `holdouts`
- `plan_scores` -> `strategize`

## `scmle.evaluation.diagnostics`

- `MulticlassCalibration` -> `Reliability`
- `ClassifierReplay` -> `Replay`
- `ConfusionMatrix` -> `Contingency`
- `resample_rows` -> `redraw`
- `MetricUncertainty` -> `Uncertainty`
- `ThresholdSweep` -> `Sweep`
- `ErrorAnalysis` -> `Errors`
- `out_of_time` -> `expired`
- `resample_count` -> `replicates`

## `scmle.evaluation.dirichlet`

- `log_probabilities` -> `featurise`

## `scmle.evaluation.exchangeability`

- `released_scores` -> `conformity`

## `scmle.evaluation.fit_health`

- `FitHealth` -> `Health`
- `assess_trial` -> `sanity`

## `scmle.evaluation.forecast`

- `truth_matrix` -> `actuals`

## `scmle.evaluation.ipcw`

- `marginal_at` -> `survive`
- `cox_at` -> `survive`
- `CensoringWeights` -> `Censoring`
- `censoring_weights` -> `reweight`
- `truncated_concordance` -> `uno`

## `scmle.evaluation.learning_curve`

- `LearningCurve` -> `Curve`

## `scmle.evaluation.longitudinal`

- `prepare_longitudinal_frame` -> `prepare`
- `fit_logistic_propensity` -> `regress`
- `require_strictly_increasing` -> `monotone`
- `influence_covariance` -> `sandwich`
- `build_period_result` -> `periodise`
- `fit_period` -> `wave`

## `scmle.evaluation.metrics`

- `MetricCatalog` -> `Repertoire`

## `scmle.evaluation.mitigation`

- `group_cuts` -> `cutoffs`

## `scmle.evaluation.multitarget`

- `MultiTargetMetric` -> `Joint`

## `scmle.evaluation.ordinal`

- `mean_absolute_class_error` -> `distance`

## `scmle.evaluation.parameter_estimation`

- `EstimatorFit` -> `Fit`
- `check_estimation_request` -> `admit`
- `update_input_digest` -> `absorb`
- `prepare_rows` -> `prepare`
- `fit_linear` -> `regress`
- `center_influence` -> `center`
- `project_random_effect_covariance` -> `project`
- `bootstrap_replicate_estimate` -> `rerun`
- `check_choices` -> `vet`
- `check_hierarchical_policy` -> `nesting`
- `fit_aipw_ate` -> `dr`
- `fit_linear_estimator` -> `ols`
- `hajek_ipw_statistics` -> `hajek`
- `hierarchical_random_effect_precision` -> `precisions`
- `reml_profile_objective` -> `deviance`
- `validate_covariance` -> `condition`
- `check_bayesian_treatment` -> `dichotomous`
- `fit_estimator` -> `compute`
- `fit_continuous_ipw_effect` -> `dosage`
- `deterministic_fold_assignments` -> `interleave`
- `validate_bayesian_prior_shape` -> `conform`
- `fit_hierarchical_random_slope_reml` -> `optimise`
- `hierarchical_gls_system` -> `gls`
- `reference_hierarchical_linear` -> `crosscheck`
- `reference_logistic` -> `corroborate`
- `draw_hierarchical_bootstrap_sample` -> `clone`
- `check_reml_bounds` -> `fence`
- `bernoulli_log_likelihood` -> `loglik`
- `check_field_support` -> `relevant`
- `fit_bayesian_estimator` -> `bayes`
- `fit_logistic` -> `logit`
- `cluster_uncertainty_diagnostics` -> `clustering`
- `aipw_limitations` -> `caveats`
- `prior_sensitivity` -> `reprior`
- `check_bayesian_policy` -> `bayesian`
- `influence_variance` -> `dispersion`
- `shift_sensitivity` -> `transport`

## `scmle.evaluation.proper_scores`

- `insample_scale` -> `naivescale`
- `interval_score` -> `winkler`

## `scmle.evaluation.quantile`

- `predicted_band` -> `corridor`
- `QuantileBand` -> `Band`
- `coverage_curve` -> `covering`
- `raw_band` -> `native`

## `scmle.evaluation.ranking`

- `query_groups` -> `group`
- `ranked_hits` -> `sort`
- `recall_at` -> `recall`
- `per_query_ndcg` -> `ndcgs`
- `query_bootstrap_ndcg` -> `cumulate`
- `precision_at` -> `topk`

## `scmle.evaluation.release`

- `ReleaseStatus` -> `Readiness`
- `apply_reliability_gate` -> `faults`
- `check_kind_coverage` -> `exhaustive`
- `diagnostic_gate_finding` -> `adjudge`
- `apply_attestation_gate` -> `certify`
- `normalize_measure` -> `quantify`
- `ReleaseEvaluation` -> `Verdict`
- `apply_evidence_index_gate` -> `countersign`
- `fairness_gate_finding` -> `audit`
- `ReleaseFinding` -> `Finding`
- `blocked_input_finding` -> `unreadable`
- `evidence_reference_finding` -> `referenced`
- `required_evidence_references` -> `citations`
- `FindingCounts` -> `Tally`
- `fairness_metric_values` -> `disparities`
- `metric_gate_finding` -> `judge`
- `evaluate_release` -> `assess`
- `FindingKind` -> `Kind`
- `check_count_values` -> `tallies`
- `diagnostic_verdict` -> `ruling`
- `explanation_quality_value` -> `grade`
- `readiness_summary` -> `tally`

## `scmle.evaluation.reliability`

- `top_label_curve` -> `topclass`

## `scmle.evaluation.replay`

- `PredictionReplay` -> `Replay`
- `RegressorPredictions` -> `Replayed`

## `scmle.evaluation.resources`

- `ResourceUsage` -> `Usage`
- `ResourceLimits` -> `Constraints`

## `scmle.evaluation.robustness`

- `GaussianNoise` -> `Noise`
- `MissingValues` -> `Blanking`

## `scmle.evaluation.selection`

- `tie_key` -> `tiebreak`
- `MeanSelector` -> `Averager`
- `probably_equivalent` -> `equivalent`
- `by_score` -> `merit`

## `scmle.evaluation.sensitivity`

- `spread_of` -> `summarise`
- `evaluation_sensitivity` -> `resplit`
- `performance_sensitivity` -> `jitter`
- `mean_score` -> `collapse`
- `training_sensitivity` -> `variability`

## `scmle.evaluation.sequential`

- `prepare_sequential_frame` -> `prepare`
- `ordered_periods` -> `order`
- `build_matrices` -> `tabulate`
- `fit_propensity` -> `regress`
- `build_regime_estimate` -> `average`
- `check_propensity_support` -> `overlap`
- `regime_covariance` -> `covary`
- `check_contrast` -> `scrutinise`
- `require_distinct_neighbours` -> `nonrepeating`

## `scmle.evaluation.shift`

- `AdversarialValidation` -> `Adversary`

## `scmle.evaluation.shift_weights`

- `WeightRefusedError` -> `RefusedError`
- `ShiftWeights` -> `Ratios`

## `scmle.evaluation.slices`

- `slice_score` -> `grade`

## `scmle.evaluation.suite`

- `full_suite` -> `lineup`

## `scmle.evaluation.survival`

- `integrated_brier` -> `brier`
- `dynamic_auc` -> `auc`
- `censoring_curve` -> `censor`
- `SurvivalMetric` -> `Survival`
- `censoring_probability` -> `survivor`
- `time_grid` -> `horizons`

## `scmle.evaluation.uplift`

- `uplift_at` -> `lift`
- `check_propensity` -> `randomised`
- `UpliftMetric` -> `Incrementality`

## `scmle.experimentation.ensemble_search`

- `EnsembleSearch` -> `Stacker`

## `scmle.experimentation.stores`

- `add_column` -> `alter`
- `NullExperimentStore` -> `Null`
- `ExperimentStore` -> `Store`

## `scmle.experimentation.strategy_search`

- `search_model` -> `tune`
- `StrategySearch` -> `Strategist`

## `scmle.experimentation.trials`

- `access_record` -> `summarise`
- `fold_weights` -> `weigh`
- `lost_trial` -> `lose`
- `TrialJob` -> `Job`
- `guarded_evaluate` -> `supervise`
- `TrialPayload` -> `Payload`
- `TrialRunner` -> `Runner`
- `runtime_requirements` -> `requirements`

## `scmle.experimentation.tuning`

- `promising_candidates` -> `shortlist`
- `tune_model` -> `optimize`
- `run_bracket` -> `ascend`
- `survivor_ids` -> `promote`
- `rung_schedule` -> `ladder`

## `scmle.explainability.counterfactual`

- `candidate_values` -> `propose`
- `scale_of` -> `measure`
- `CounterfactualSearch` -> `Recourse`
- `n_changed` -> `edits`

## `scmle.explainability.dependence`

- `PartialDependence` -> `Dependence`
- `numeric_target` -> `numerify`

## `scmle.explainability.importance`

- `PermutationImportance` -> `Importance`

## `scmle.explainability.interaction`

- `sort_key` -> `rank`
- `PairwiseInteraction` -> `Pairwise`

## `scmle.explainability.local`

- `OcclusionExplainer` -> `Occlusion`

## `scmle.explainability.quality`

- `validate_score` -> `validate`
- `QualityEvaluation` -> `Evaluation`
- `GroundTruthEvaluation` -> `Comparison`
- `GroundTruthSuiteEvaluation` -> `Suite`
- `explanation_ranking` -> `rank`
- `ranking_stability` -> `topk`
- `QualityThresholds` -> `Thresholds`
- `ExplanationGroundTruth` -> `Truth`
- `evaluate_ground_truth` -> `truth`
- `evaluate_ground_truth_suite` -> `referee`
- `linear_contribution_report` -> `decompose`

## `scmle.explainability.suite`

- `build_evidence` -> `substantiate`

## `scmle.features.feature_graph`

- `IsMissing` -> `Missingness`
- `DatePart` -> `Calendar`
- `RollingStd` -> `Volatility`
- `get_op` -> `lookup`
- `entity_keys` -> `identify`
- `compute_with_history` -> `backfill`
- `history_columns` -> `historical`
- `split_nodes` -> `segregate`
- `history_rows` -> `depth`
- `build_history` -> `retain`
- `FeatureOp` -> `Operation`
- `required_raw_inputs` -> `roots`
- `OrderedOp` -> `Sequential`
- `SeriesFeatureBuilder` -> `Temporal`
- `FeatureGraphTransformer` -> `Transformer`
- `RollingMean` -> `Rolling`

## `scmle.governance.attestation`

- `canonical_digest` -> `checksum`
- `required_text` -> `mandatory`
- `ReleaseAttestation` -> `Attestation`

## `scmle.governance.deployment_ledger`

- `apply_free` -> `accept`
- `apply_challenger` -> `replay`
- `apply_escalation` -> `escalate`
- `apply_attestation` -> `attest`
- `apply_used` -> `spend`
- `apply_envelope` -> `issue`
- `apply_envelope_used` -> `consume`
- `apply_envelope_revoked` -> `revoke`
- `apply_controller` -> `journal`
- `apply_experiment` -> `start`
- `apply_assignment` -> `assign`
- `apply_rollout_decision` -> `confirm`
- `apply_halt` -> `halt`
- `require_promotion` -> `elond`
- `DeploymentLedgerError` -> `MisuseError`
- `ReplyDecision` -> `Reply`
- `require_object_body` -> `mapped`
- `key_fingerprint` -> `thumbprint`

## `scmle.governance.envelope`

- `signature_ok` -> `verifies`
- `EnvelopeAction` -> `Action`
- `EnvelopeRefused` -> `RefusedError`
- `EnvelopeGuard` -> `Guard`

## `scmle.governance.escalation`

- `RiskCoverage` -> `Curve`
- `ChowCheck` -> `Comparison`
- `select_threshold` -> `select`
- `chow_check` -> `adjudicate`
- `everything_escalates` -> `saturated`
- `set_size_score` -> `ambiguity`

## `scmle.governance.keyring`

- `can_verify` -> `verifies`
- `SignatureEnvelope` -> `Wrapper`
- `SigningKeyRegistry` -> `Keyring`
- `KeyState` -> `State`
- `SigningKeyRecord` -> `Credential`

## `scmle.governance.lifecycle`

- `note_rows` -> `tally`
- `defer_to_rollout` -> `delegate`
- `restore_previous` -> `revert`
- `read_state` -> `recall`
- `write_state` -> `persist`
- `split_fresh` -> `bisect`
- `RollbackOutcome` -> `Outcome`
- `promote_challenger` -> `elevate`
- `review_locked` -> `locked`

## `scmle.governance.local_faults`

- `stop_child` -> `halt`
- `write_events` -> `accept`
- `reject_over_budget` -> `cap`
- `reject_over_memory_budget` -> `ration`
- `fail_connector` -> `unreachable`
- `LocalFaultExecutor` -> `Executor`

## `scmle.governance.loop`

- `ReplyOutcome` -> `Consequence`
- `json_ready` -> `jsonify`
- `build_monitors` -> `arm`
- `load_state` -> `restore`
- `process_batch` -> `feed`
- `update_challengers` -> `challenge`
- `time_out` -> `expire`
- `check_feedback` -> `performativity`
- `promo_level` -> `alpha`
- `register_challenger` -> `enroll`
- `rewrite_ledger` -> `rewrite`
- `watch_rollback` -> `surveil`
- `verify_ledger` -> `recheck`
- `estimate_signed` -> `centred`
- `guard_registry` -> `intercept`
- `silence_alert` -> `silence`
- `retrain_challenger` -> `refit`
- `enter_halt` -> `suspend`
- `decide_rollback` -> `propose`
- `execute_rollback` -> `revert`
- `decide_queue` -> `drain`

## `scmle.governance.model_card`

- `ModelCard` -> `Card`

## `scmle.governance.never_list`

- `pending_for` -> `outstanding`
- `NeverAction` -> `Forbidden`
- `question_for` -> `interrogate`
- `valid_attestation` -> `vouch`

## `scmle.governance.registry`

- `promote_locked` -> `relabel`
- `validate_target` -> `validate`
- `PromotionDecision` -> `Verdict`
- `attach_guard` -> `attach`
- `PromotionApproval` -> `Sanction`
- `VersionRecord` -> `Release`
- `content_id_of` -> `identify`
- `register_locked` -> `enroll`
- `check_promotion` -> `vet`

## `scmle.governance.release_state`

- `record_event` -> `log`
- `last_ledger_event` -> `recall`
- `recorded_findings` -> `compare`
- `state_of` -> `lookup`
- `commit_promotion` -> `finalize`
- `commit_rollback` -> `rewind`
- `deployed_version` -> `live`
- `stop_rollout` -> `halt`
- `require_previous` -> `predecessor`

## `scmle.governance.reliability`

- `FaultArtifact` -> `Emission`
- `FaultInjectionHarness` -> `Harness`

## `scmle.governance.review`

- `IndependentReleaseReview` -> `Signoff`
- `ReviewDecision` -> `Verdict`
- `ReviewClaimKind` -> `Kind`
- `ReviewClaim` -> `Recomputation`
- `require_independence` -> `separation`
- `require_claims` -> `vet`

## `scmle.governance.rollout_hook`

- `RolloutHook` -> `Hook`

## `scmle.governance.sbom`

- `build_service` -> `catalogue`

## `scmle.inference.guard`

- `NotReadyError` -> `UnreadyError`
- `AdmissionControl` -> `Admission`
- `new_request_id` -> `mint`

## `scmle.inference.mapping`

- `ColumnMapping` -> `Mapper`

## `scmle.inference.modality_serving`

- `new_server_request_id` -> `mint`
- `RejectedRequestError` -> `RejectedError`
- `request_identity` -> `identify`
- `admit_request` -> `screen`
- `read_payload` -> `receive`
- `set_gateway` -> `protect`

## `scmle.inference.novelty`

- `far_out_fences` -> `fence`
- `NoveltyDetector` -> `Strangeness`

## `scmle.inference.onnx_export`

- `register_booster_converters` -> `enrol`
- `is_token_imputer` -> `imputes`
- `without_casts` -> `uncast`

## `scmle.inference.packaging`

- `write_service` -> `scaffold`

## `scmle.inference.parity`

- `GoldenSet` -> `Goldens`
- `load_golden` -> `goldens`
- `reference_bundle` -> `handwrite`
- `expected_outputs` -> `expect`
- `check_remote` -> `crosscheck`

## `scmle.inference.serving`

- `synthetic_record` -> `synthesise`
- `warm_up` -> `warm`
- `enforce_policy` -> `enforce`
- `load_in_background` -> `boot`
- `observe_request` -> `observe`
- `observe_rows` -> `feed`
- `ReferenceServer` -> `Listener`
- `read_body` -> `receive`
- `answer_prediction` -> `answer`
- `RequestObserver` -> `Observer`
- `respond_frame` -> `infer`
- `BatchServing` -> `Batcher`

## `scmle.inference.validation`

- `row_report` -> `describe`
- `InputValidator` -> `Validator`

## `scmle.integrations.ray_backend`

- `RayBackend` -> `Remote`

## `scmle.intelligence.fingerprint`

- `missingness_patterns` -> `summarise`
- `scale_range` -> `magnitudes`
- `build_fingerprint` -> `imprint`
- `redundant_pairs` -> `redundant`
- `order_drift` -> `ordering`
- `text_like_columns` -> `texts`

## `scmle.intelligence.knowledge`

- `MetaLearner` -> `Recommender`

## `scmle.intelligence.planner`

- `MemoryFilter` -> `Memory`
- `BudgetFilter` -> `Budget`
- `IncrementalFilter` -> `Streaming`
- `SerializableFilter` -> `Persistence`
- `CategoricalPrioritizer` -> `Cardinality`
- `ExclusionFilter` -> `Exclusion`
- `ApprovalFilter` -> `Approval`
- `HistoryPrioritizer` -> `History`
- `StrategyRecorder` -> `Strategy`
- `TuningRecorder` -> `Tuning`
- `EnsembleRecorder` -> `Ensemble`
- `PlanningContext` -> `Situation`

## `scmle.intelligence.recommendations`

- `ImbalanceAdvice` -> `Imbalance`
- `MissingnessAdvice` -> `Missingness`
- `LeakageAdvice` -> `Leakage`
- `DuplicateAdvice` -> `Duplication`
- `SmallDataAdvice` -> `Scarcity`

## `scmle.models.boosting.early_stopping`

- `stopping_arguments` -> `arm`
- `recorded_iteration` -> `recall`
- `EarlyStoppingClassifier` -> `Classifier`
- `EarlyStoppingRegressor` -> `Regressor`
- `HoldoutEarlyStopping` -> `Holdout`

## `scmle.models.conformance`

- `check_conformance` -> `comply`
- `toy_problem` -> `toy`
- `check_declared_capabilities` -> `smoke`
- `check_search_space` -> `searchable`

## `scmle.models.deeplearning.architectures`

- `MlpArchitecture` -> `Mlp`
- `ResidualArchitecture` -> `Residual`
- `EnsembleArchitecture` -> `Ensemble`
- `TransformerArchitecture` -> `Transformer`
- `SmoothClip` -> `Saturation`
- `RobustMlpArchitecture` -> `Robust`
- `EnsembleLinear` -> `Affine`

## `scmle.models.deeplearning.contracts`

- `CheckpointContract` -> `Checkpoint`
- `ExplanationContract` -> `Explainability`
- `FeatureExplanation` -> `Contribution`
- `ModelFamilyContract` -> `Boundary`
- `model_family_contract` -> `resolve`
- `validate_features` -> `validate`
- `InferenceContract` -> `Contract`

## `scmle.models.deeplearning.engines`

- `UpdatePlan` -> `Plan`
- `plan_updates` -> `apportion`
- `training_arrays` -> `prepare`
- `set_learning_rate` -> `adjust`
- `check_options` -> `vet`
- `new_network` -> `construct`
- `new_optimizer` -> `instantiate`

## `scmle.models.deeplearning.estimators`

- `TabPfnEstimator` -> `TabPfn`
- `KerasEstimator` -> `Keras`

## `scmle.models.deeplearning.jepa`

- `JepaEstimator` -> `Embedder`

## `scmle.models.deeplearning.jepa_engine`

- `JepaNetwork` -> `Network`
- `validated_matrix` -> `validate`
- `check_hyperparameters` -> `vet`
- `train_batch` -> `learn`

## `scmle.models.deeplearning.keras_engine`

- `load_keras` -> `load`
- `build_network` -> `build`

## `scmle.models.deeplearning.training`

- `resolve_batch_size` -> `batching`
- `learning_rate_at` -> `anneal`

## `scmle.models.documents`

- `mean_characters` -> `measure`
- `term_ablation_explanation` -> `ablate`

## `scmle.models.ensembles`

- `GreedyBlender` -> `Blender`
- `members_of` -> `enlist`

## `scmle.models.forecasting.estimators`

- `ForecastEstimator` -> `Forecaster`
- `LastValueForecaster` -> `Naive`

## `scmle.models.modality_lifecycle`

- `FeatureBatch` -> `Batch`
- `DatasetPartitions` -> `Partitions`
- `check_report_identifies_package` -> `identify`
- `parse_signature` -> `unseal`
- `require_string_list` -> `require`
- `mapping_field` -> `pluck`
- `check_stage_progress` -> `sequence`
- `check_content_digest` -> `attest`
- `raw_span_occlusion_scores` -> `mask`
- `raw_pixel_occlusion_terms` -> `occlude`
- `raw_waveform_window_scores` -> `silence`
- `raw_frame_occlusion_scores` -> `blank`
- `masked_decoder` -> `blackout`
- `pixel_feature_values` -> `summarise`
- `record_performance` -> `clock`
- `IngestionStage` -> `Ingestion`
- `ValidationStage` -> `Validation`
- `ProfilingStage` -> `Profiling`
- `SplittingStage` -> `Splitting`
- `FeaturePreparationStage` -> `Preparation`
- `ModellingStage` -> `Modelling`
- `EvaluationStage` -> `Evaluation`
- `RepeatedExplanation` -> `Stability`
- `zero_ablation_consistency` -> `ablate`
- `repeated_explanations` -> `perturb`
- `linear_decision_fidelity` -> `replicate`
- `ground_truth_evidence` -> `corroborate`
- `PackagingStage` -> `Packaging`
- `InferenceStage` -> `Inference`
- `MonitoringStage` -> `Monitoring`
- `DocumentationStage` -> `Documentation`
- `RecoveryAndResourceStage` -> `Recovery`
- `RunPlan` -> `Plan`
- `ensure_not_cancelled` -> `poll`
- `remove_package` -> `discard`
- `check_observed_modality` -> `conform`
- `Context` -> `Board` (frozen; stages return their product instead of
  setting attributes on it)
- `clocked` -> `measure` (reads the engine's stage timings)
- `check_checkpoint_presence` -> `expect`
- `load_resume_checkpoint` -> `reload`
- `verified_completed_report` -> `verify`
- `persist_checkpoint` -> `persist`
- `evaluate_performance` -> `benchmark`
- `normalize_json_object` -> `normalise`
- `VideoPreparer` -> `Footage`
- `check_package_signature` -> `authenticate`
- `parse_package` -> `unpack`
- `perturbed_contribution_reports` -> `sensitivities`
- `check_run_option_types` -> `typecheck`
- `check_package_classifier` -> `vet`
- `RasterPreparer` -> `Imagery`
- `TextPreparer` -> `Plaintext`
- `check_checkpoint_options` -> `coherent`
- `one_hop_subgraph` -> `neighbourhood`
- `CurationStage` -> `Curating`
- `execute_with_performance` -> `clocked`
- `is_sha256` -> `hashlike`
- `pixel_feature_names` -> `headers`
- `DataExplainabilityStage` -> `Composition`
- `parse_stage_evidence` -> `rehydrate`

## `scmle.models.multitarget.adapters`

- `MultilabelLogistic` -> `Logistic`
- `MultiForest` -> `Forest`

## `scmle.models.multitarget.estimators`

- `NativeMultiOutput` -> `Ensemble`

## `scmle.models.multitarget.wrapper`

- `MultiTargetEstimator` -> `Multitarget`
- `MultiOutputEstimator` -> `Multioutput`

## `scmle.models.ordinal.estimators`

- `level_probabilities` -> `apportion`
- `best_scale` -> `tune`

## `scmle.models.ranking.wrapper`

- `QueryAwareEstimator` -> `Ranker`

## `scmle.models.registry`

- `with_builtins` -> `stock`
- `user_adapters` -> `extensions`
- `add_user_adapter` -> `adopt`
- `remove_user_adapter` -> `deregister`

Removed in favour of the shared plugin registry (`scmle.runtime.plugins`),
with no forwarder:

- `extensions()` -> `plugins.REGISTRY.entries(plugins.Kind.ESTIMATORS)`
- `adopt(adapter)` -> `plugins.REGISTRY.enrol(plugins.Kind.ESTIMATORS,
  adapter.name, adapter)`
- `deregister(name)` -> `plugins.REGISTRY.withdraw(plugins.Kind.ESTIMATORS,
  name)`

## `scmle.models.sklearn.bagging`

- `BaggedTree` -> `Bagger`

## `scmle.models.sklearn.classical`

- `SupportVector` -> `Svm`

## `scmle.models.survival.adapters`

- `DiscreteTime` -> `Hazard`

## `scmle.models.survival.estimators`

- `interval_of` -> `locate`
- `step_lookup` -> `stair`
- `MarginalSurvival` -> `Marginal`
- `CoxRegressor` -> `Hazards`

## `scmle.models.thresholds`

- `optimize_threshold` -> `argmax`
- `GroupAssigner` -> `Grouper`
- `F1Objective` -> `F1`
- `GroupClassifier` -> `Segmenter`
- `AccuracyObjective` -> `Accuracy`
- `around_fitted` -> `around`
- `CostObjective` -> `Costs`

## `scmle.models.uplift.estimators`

- `ZeroEffect` -> `Inert`
- `outcome_model` -> `booster`
- `TwoModelLearner` -> `TLearner`

## `scmle.models.weighting`

- `WeightedRegressor` -> `Regressor`
- `WeightedEstimator` -> `Reweighter`
- `WeightedClassifier` -> `Classifier`

## `scmle.models.wrappers`

- `FitParamsRegressor` -> `Curried`
- `LabelEncodedClassifier` -> `Encoded`

## `scmle.monitoring.abtest`

- `score_arm` -> `tally`

## `scmle.monitoring.alerts`

- `AlertDeliveryError` -> `DeliveryError`
- `AlertDelivery` -> `Delivery`
- `AlertSink` -> `Sink`
- `successful_alerts` -> `delivered`
- `dispatch_locked` -> `relay`
- `JsonlAlertSink` -> `Jsonl`
- `WebhookAlertSink` -> `Pager`
- `AlertDispatcher` -> `Dispatcher`

## `scmle.monitoring.champion`

- `ChampionChallenger` -> `Referee`

## `scmle.monitoring.events`

- `enforce_retention_locked` -> `prune`
- `to_plain` -> `unwrap`
- `PredictionEvent` -> `Served`
- `log_predictions` -> `chronicle`
- `OutcomeEvent` -> `Outcome`
- `inference_timestamp` -> `moment`
- `enforce_retention` -> `purge`

## `scmle.monitoring.incidents`

- `event_digest` -> `digest`
- `require_record` -> `require`
- `IncidentStatus` -> `Phase`
- `check_transition` -> `proceed`
- `IncidentWorkflow` -> `Incidents`
- `append_event` -> `log`

## `scmle.monitoring.labels`

- `RandomizationCheck` -> `Uniformity`
- `permits_action` -> `actionable`
- `stream_mechanism` -> `worst`
- `BatchEstimate` -> `Estimate`
- `estimate_batch` -> `weigh`
- `check_randomization` -> `randomization`
- `bypass_test` -> `circularity`
- `feedback_verdict` -> `assessment`

## `scmle.monitoring.monitor`

- `model_output` -> `infer`
- `ModelMonitor` -> `Watcher`
- `PerformanceAdvisor` -> `Degradation`
- `UnseenCategoryAdvisor` -> `Novelty`

## `scmle.monitoring.observability`

- `ObservabilityEvaluation` -> `Evaluation`

## `scmle.monitoring.reference`

- `DistributionReference` -> `Reference`
- `reference_from_dict` -> `rebuild`
- `adjusted_psi` -> `adjust`
- `population_stability_index` -> `divergence`
- `NumericReference` -> `Deciles`
- `ReferenceProfile` -> `Baseline`

## `scmle.monitoring.sequential_tests`

- `start_term` -> `spawn`
- `PairedEProcess` -> `Comparison`
- `BettingTest` -> `Betting`
- `update_gap` -> `ingest`
- `MixtureTest` -> `Mixture`
- `ConfidenceSequence` -> `Confidence`
- `RiskAlarm` -> `Tripwire`

## `scmle.monitoring.shadow`

- `ShadowEvaluator` -> `Understudy`

## `scmle.monitoring.slo`

- `SLOEvaluation` -> `Assessment`
- `SLOStatus` -> `Status`
- `SLOTarget` -> `Slo`

## `scmle.operations.continuous`

- `canonical_csv` -> `serialize`
- `pending_id` -> `find`
- `start_challenger` -> `train`
- `check_after_promotion` -> `followup`
- `judge_retraining` -> `decide`
- `of_kind` -> `select`
- `bootstrap_difference` -> `contrast`
- `feed_labels` -> `absorb`
- `feed_outcomes` -> `feed`
- `holdback_assignment` -> `reserve`
- `promotion_proposals` -> `nominations`

## `scmle.operations.controller`

- `authorized_retrain` -> `train`

## `scmle.operations.cost`

- `from_allocation` -> `allocate`

## `scmle.operations.faults`

- `golden_spec` -> `specify`
- `inverted_spec` -> `invert`
- `ready_after` -> `boot`
- `corrupt_copy` -> `corrupt`
- `model_file_digest` -> `digest`
- `work_folder` -> `provision`
- `kill_after` -> `interrupt`
- `state_writer_trials` -> `stress`
- `rolling_restart` -> `restart`
- `register_image` -> `enroll`
- `detect_performance_loss` -> `degradation`
- `secret_rotation` -> `rekey`
- `metrics_destination_outage` -> `blackout`
- `audit_continuity` -> `resilience`
- `await_unready` -> `failing`
- `ProcessPlane` -> `Processes`

## `scmle.operations.logs`

- `traceparent_for` -> `traceheader`
- `trace_for` -> `propagate`
- `StructuredLog` -> `Journal`
- `new_trace_id` -> `traceid`

## `scmle.operations.metrics`

- `render_labels` -> `stringify`
- `merged_histogram` -> `merge`
- `render_histogram` -> `tabulate`
- `ServiceMetrics` -> `Instrumentation`
- `record_resources` -> `poll`
- `format_number` -> `spell`
- `MetricsRegistry` -> `Registry`
- `cpu_seconds` -> `cpu`

## `scmle.operations.notify`

- `urllib_transport` -> `courier`

## `scmle.operations.respond`

- `ResponseDesk` -> `Desk`
- `telemetry_path` -> `archive`

## `scmle.operations.signals`

- `service_signals` -> `assess`
- `data_signals` -> `gauge`
- `performance_signals` -> `degradation`
- `zero_one_losses` -> `misses`

## `scmle.optimization.optimizers`

- `suggest_choice` -> `choose`
- `GridOptimizer` -> `Grid`
- `OptunaOptimizer` -> `Parzen`
- `create_optimizer` -> `instantiate`
- `RandomOptimizer` -> `Uniform`

## `scmle.runners.base`

- `cost_of` -> `estimate`
- `confirm_stopped` -> `confirm`
- `manifest_key` -> `locate`
- `JobHandle` -> `Ticket`
- `JobStatus` -> `Status`
- `JobState` -> `State`
- `RunConflictError` -> `ConflictError`

## `scmle.runners.entrypoint`

- `spec_from_store` -> `respec`
- `open_store` -> `mount`
- `load_workload` -> `resolve`

## `scmle.runners.local`

- `JobStoppedError` -> `StoppedError`
- `JobInterruptedError` -> `PreemptedError`
- `JobContext` -> `Context`

## `scmle.runners.project`

- `project_options` -> `configure`
- `WorkdirSync` -> `Mirror`
- `saved_run` -> `locate`

## `scmle.runners.reproducibility`

- `for_metric` -> `lookup`

## `scmle.runners.roles`

- `allows_write` -> `permits`
- `need_write` -> `permit`

## `scmle.sampling.pseudo_labeling`

- `SelfTrainingOutcome` -> `Outcome`
- `confident_rows` -> `assured`
- `augmented_fit` -> `selftrain`

## `scmle.sampling.resampling`

- `JitterOverSampler` -> `Jittered`
- `IndexResampler` -> `Indexed`

## `scmle.sampling.strategies`

- `ClassWeighting` -> `Weighting`
- `FoldResampling` -> `Resampling`
- `BorderlineSmote` -> `Borderline`
- `LogTransform` -> `Logarithm`
- `RareTarget` -> `Rarity`
- `TargetEncoding` -> `Encoding`
- `FeatureConstruction` -> `Construction`
- `FeatureSelection` -> `Selection`
- `MissingIndicators` -> `Indicators`
- `TargetTransform` -> `Transformation`

## `scmle.sampling.synthesis`

- `SyntheticGenerator` -> `Synthesizer`
- `GaussianCopulaGenerator` -> `Copula`

## `scmle.security.access`

- `from_environment` -> `load`

## `scmle.security.remote`

- `fetch_json` -> `retrieve`
- `revocation_list_of` -> `revoked`

## `scmle.security.tokens`

- `int_from_segment` -> `unpack`
- `check_window` -> `validate`
- `optional_float` -> `coerce`
- `parse_object` -> `parse`
- `check_claims` -> `admit`
- `number_claim` -> `quantify`
- `scopes_of` -> `collect`
- `current_revocations` -> `denylist`
- `decode_segment` -> `unbase`
- `encode_segment` -> `pack`
- `from_jwk` -> `jwk`
- `from_jwks` -> `jwks`

## `scmle.trail.chain`

- `manifest_of` -> `inventory`
- `signature_for` -> `sign`
- `check_chain` -> `linkage`
- `check_steps` -> `rederive`

## `scmle.trail.inputs`

- `section_payload` -> `cover`
- `missing_fields` -> `lack`
- `signature_problem` -> `diagnose`
- `structure_problems` -> `lint`

## `scmle.trail.records`

- `sha256_file` -> `checksum`

## `scmle.trail.show`

- `facts_lines` -> `describe`

## `scmle.trail.trace`

- `check_charter_signature` -> `verify`
- `report_step` -> `recompute`
- `reconcile_feed` -> `reconcile`
- `outcomes_step` -> `observe`

## `scmle.unsupervised.clustering`

- `find_clusters` -> `discover`
- `external_scores` -> `compare`
- `score_candidate` -> `attempt`

## `scmle.workflow.definition`

- `check_name` -> `vet`
- `group_limit` -> `quota`
- `has_approval_upstream` -> `gated`

## `scmle.workflow.executor`

- `StepState` -> `Phase`
- `active_runs` -> `scan`
- `saved_progress` -> `restore`
- `skip_if_upstream_failed` -> `skip`
- `can_start` -> `admit`
- `schedule_ready_steps` -> `dispatch`
- `collect_finished_steps` -> `collect`
- `close_run` -> `close`
- `final_state` -> `derive`
- `recorded_cost` -> `tally`
- `approval_payload` -> `compose`
- `settle_approval` -> `settle`
- `RunInFlightError` -> `BusyError`
- `save_step` -> `stash`
- `take_lease` -> `acquire`
- `sign_approval` -> `decide`
- `StepTimeoutError` -> `DeadlineError`
- `submit_approval` -> `ratify`
- `release_lease` -> `relinquish`
- `StepInterruptedError` -> `PreemptedError`
- `settle_approval_step` -> `adjudicate`

## `scmle.workflow.handlers`

- `runner_handler` -> `delegate`

## `scmle.workflow.schedule`

- `last_slot` -> `load`

## Defined in several modules

These names are defined in more than one place (the same method on several
classes, or the same helper in several modules); every definition was
renamed to the same word. The modules are listed after each entry.

- `accepts_weights` -> `weightable` (`scmle.contracts.metrics`, `scmle.evaluation.concordance`, `scmle.evaluation.forecast`, `scmle.evaluation.multitarget`, `scmle.evaluation.ranking`, `scmle.evaluation.survival`, `scmle.evaluation.uplift`, `scmle.models.weighting`)
- `available_events` -> `unconsumed` (`scmle.data.readers.incremental`)
- `BudgetMeter` -> `Meter` (`scmle.data.ingest.budget`, `scmle.runners.base`)
- `build_runner` -> `rig` (`scmle.core.causal_claim`, `scmle.data.framing.claim`, `scmle.evaluation.coverage_confirm`)
- `canonical_json` -> `canonize` (`scmle.contracts.capabilities`, `scmle.contracts.evaluation`, `scmle.contracts.evidence`, `scmle.contracts.explanations`, `scmle.contracts.lineage`, `scmle.contracts.observability`, `scmle.contracts.tasks`, `scmle.data.catalog`, `scmle.deploy.contract`, `scmle.evaluation.release`, `scmle.governance.review`)
- `categorical_params` -> `nominals` (`scmle.contracts.models`, `scmle.models.boosting.boosters`, `scmle.models.sklearn.classical`)
- `check_counts` -> `census` (`scmle.data.catalog`, `scmle.data.modalities.geospatial`, `scmle.data.modalities.graph`, `scmle.evaluation.sequential`)
- `check_covariance` -> `invertible` (`scmle.evaluation.longitudinal`, `scmle.evaluation.parameter_estimation`, `scmle.evaluation.sequential`)
- `check_declared_columns` -> `conform` (`scmle.api.non_tabular`, `scmle.api.project`, `scmle.data.robustness.report`, `scmle.evaluation.longitudinal`, `scmle.evaluation.parameter_estimation`, `scmle.evaluation.sequential`, `scmle.models.modality_lifecycle`)
- `check_manifest` -> `audit` (`scmle.contracts.capabilities`, `scmle.contracts.evaluation`, `scmle.core.stages`, `scmle.data.detectors.certificates`, `scmle.data.ledger.ledger`, `scmle.data.modalities.curation`, `scmle.deploy.gate`, `scmle.deploy.verify`, `scmle.evaluation.release`, `scmle.governance.registry`, `scmle.models.modality_lifecycle`, `scmle.trail.chain`)
- `check_multiplicity` -> `plurality` (`scmle.core.ingest_stage`, `scmle.data.ingest.synthesize`)
- `check_policy` -> `enforce` (`scmle.contracts.evaluation`, `scmle.data.ledger.confirm`, `scmle.deploy.vuln_gate`, `scmle.inference.serving`)
- `check_rollback` -> `revertible` (`scmle.governance.lifecycle`, `scmle.governance.rollout_hook`)
- `check_row_accounting` -> `conserve` (`scmle.evaluation.longitudinal`, `scmle.evaluation.parameter_estimation`)
- `check_subject_and_time` -> `situate` (`scmle.evaluation.longitudinal`, `scmle.evaluation.sequential`)
- `checkpoint_manifest` -> `inventory` (`scmle.artifacts.bundle`, `scmle.artifacts.claims_audit`, `scmle.core.stages`, `scmle.models.deeplearning.estimators`, `scmle.models.deeplearning.jepa`, `scmle.trail.chain`)
- `clear_pending_acknowledgement` -> `retract` (`scmle.data.readers.incremental`, `scmle.data.readers.streaming`)
- `column_of` -> `locate` (`scmle.api.project`, `scmle.artifacts.claims_audit`, `scmle.data.ingest.declared`, `scmle.data.modalities.geospatial`, `scmle.data.readers.streaming`, `scmle.data.splitting.duplicates`, `scmle.data.store.objectstore`, `scmle.data.store.quality`, `scmle.integrations.mlflow_store`, `scmle.models.survival.estimators`, `scmle.runners.base`, `scmle.runners.project`)
- `commit_with_writer` -> `finalize` (`scmle.data.readers.incremental`, `scmle.data.readers.streaming`, `scmle.governance.release_state`)
- `CommittedState` -> `Settlement` (`scmle.data.readers.incremental`, `scmle.data.readers.streaming`)
- `convert_numeric_columns` -> `numericize` (`scmle.evaluation.longitudinal`, `scmle.evaluation.sequential`)
- `DatasetCard` -> `Datasheet` (`scmle.contracts.data`, `scmle.data.modalities.curation`)
- `DecisionAction` -> `Edict` (`scmle.contracts.experiments`, `scmle.data.charter.contracts`)
- `default_rules` -> `ruleset` (`scmle.intelligence.planner`, `scmle.intelligence.recommendations`)
- `default_suite` -> `panoply` (`scmle.evaluation.diagnostics`, `scmle.explainability.suite`)
- `deliver_pending_acknowledgement` -> `handoff` (`scmle.data.readers.incremental`, `scmle.data.readers.streaming`)
- `digest_of` -> `distill` (`scmle.contracts.data`, `scmle.deploy.observation`, `scmle.governance.ledger`, `scmle.workflow.executor`)
- `encode_target` -> `vectorize` (`scmle.data.admissibility.leakage`, `scmle.data.ledger.explore`, `scmle.models.deeplearning.engines`, `scmle.models.deeplearning.keras_engine`)
- `estimate_for` -> `reckon` (`scmle.data.identification.run`)
- `ever_crossed` -> `surpassed` (`scmle.decision.anytime`, `scmle.monitoring.sequential_tests`)
- `excludes_zero` -> `conclusive` (`scmle.data.identification.run`, `scmle.data.robustness.stability`)
- `exclusion_reason` -> `rationale` (`scmle.data.validation.columns`)
- `extra_state` -> `surplus` (`scmle.models.deeplearning.foundation`)
- `FieldProvenance` -> `Pedigree` (`scmle.data.admissibility.provenance`, `scmle.data.detectors.outliers`)
- `fingerprint_frame` -> `imprint` (`scmle.data.modalities.image`, `scmle.evaluation.longitudinal`, `scmle.evaluation.sequential`, `scmle.intelligence.fingerprint`)
- `from_observation` -> `glean` (`scmle.contracts.data`, `scmle.data.catalog`)
- `gate_status` -> `adjudication` (`scmle.data.admissibility.leakage`, `scmle.data.detectors.pipeline`, `scmle.data.robustness.stability`)
- `global_explanation` -> `overview` (`scmle.models.documents`, `scmle.models.images`)
- `gpu_usable` -> `accelerated` (`scmle.contracts.models`, `scmle.models.deeplearning.networks`)
- `group_ids` -> `cohorts` (`scmle.data.modalities.audio`, `scmle.data.modalities.image`, `scmle.data.modalities.video`, `scmle.models.modality_lifecycle`)
- `has_future_leakage` -> `lookahead` (`scmle.data.modalities.geospatial`, `scmle.data.modalities.graph`, `scmle.data.modalities.video`)
- `independent_reference` -> `referee` (`scmle.evaluation.longitudinal`, `scmle.evaluation.sequential`, `scmle.explainability.quality`)
- `is_valid_request_id` -> `wellformed` (`scmle.inference.guard`, `scmle.inference.modality_serving`)
- `issue_token` -> `mint` (`scmle.data.custody.sealed`, `scmle.data.ledger.confirm`, `scmle.data.splitting.splitters`, `scmle.evaluation.reconcile`, `scmle.governance.vault`, `scmle.inference.guard`, `scmle.inference.modality_serving`)
- `KeySet` -> `Keystore` (`scmle.security.remote`, `scmle.security.tokens`)
- `kind_of` -> `categorize` (`scmle.data.store.snapshot`, `scmle.data.validation.columns`)
- `load_checkpoint` -> `restore` (`scmle.api.project`, `scmle.artifacts.bundle`, `scmle.contracts.modalities`, `scmle.core.orchestrator`, `scmle.data.custody.manifest`, `scmle.data.readers.registry`, `scmle.data.store.processing`, `scmle.governance.loop`, `scmle.governance.release_state`, `scmle.models.deeplearning.estimators`, `scmle.models.deeplearning.jepa`, `scmle.runners.project`, `scmle.workflow.executor`)
- `load_json` -> `deserialize` (`scmle.data.charter.contracts`, `scmle.data.readers.connectors`, `scmle.deploy.vuln_gate`)
- `load_pending_acknowledgement` -> `reclaim` (`scmle.data.readers.incremental`, `scmle.data.readers.streaming`)
- `load_result` -> `recall` (`scmle.api.non_tabular`, `scmle.api.sequential`, `scmle.artifacts.claims_audit`, `scmle.contracts.qualification`, `scmle.core.orchestrator`, `scmle.evaluation.ranking`, `scmle.governance.lifecycle`, `scmle.governance.release_state`, `scmle.models.boosting.early_stopping`)
- `local_explanation` -> `spotlight` (`scmle.models.documents`, `scmle.models.images`)
- `lock_path` -> `lockfile` (`scmle.data.readers.incremental`, `scmle.data.readers.streaming`)
- `loss_name` -> `objective` (`scmle.evaluation.parameter_estimation`, `scmle.models.deeplearning.keras_engine`, `scmle.models.survival.estimators`)
- `meta_learner` -> `stacker` (`scmle.models.ensembles`)
- `modality_notes` -> `remarks` (`scmle.models.modality_lifecycle`)
- `modality_specific_explanation` -> `elucidate` (`scmle.models.modality_lifecycle`)
- `ObjectStore` -> `Depot` (`scmle.data.store.objectstore`, `scmle.deploy.mocks`)
- `observe_features` -> `sense` (`scmle.inference.serving`, `scmle.operations.signals`)
- `out_of_fold_probabilities` -> `heldout` (`scmle.data.detectors.labels`, `scmle.models.thresholds`)
- `output_units` -> `dimensionality` (`scmle.models.deeplearning.engines`, `scmle.models.deeplearning.keras_engine`)
- `period_label` -> `periodize` (`scmle.evaluation.longitudinal`, `scmle.evaluation.sequential`)
- `predicted_class_score` -> `confidence` (`scmle.models.documents`, `scmle.models.images`)
- `raise_unsupported` -> `refuse` (`scmle.contracts.capabilities`, `scmle.contracts.modalities`, `scmle.data.framing.refusal`, `scmle.data.identification.run`, `scmle.deploy.verify`, `scmle.security.access`)
- `record_request` -> `tally` (`scmle.api.results`, `scmle.artifacts.claims_audit`, `scmle.contracts.performance`, `scmle.core.stages`, `scmle.data.catalog`, `scmle.data.ledger.explore`, `scmle.data.modalities.graph`, `scmle.evaluation.release`, `scmle.governance.lifecycle`, `scmle.inference.serving`, `scmle.monitoring.abtest`, `scmle.operations.metrics`, `scmle.operations.signals`, `scmle.workflow.executor`)
- `record_trial` -> `transcribe` (`scmle.core.context`, `scmle.experimentation.stores`, `scmle.integrations.mlflow_store`)
- `rejection_reason` -> `objection` (`scmle.contracts.models`, `scmle.models.deeplearning.networks`)
- `require_fitted` -> `preflight` (`scmle.models.documents`, `scmle.models.images`)
- `resident_bytes` -> `residency` (`scmle.core.limits`, `scmle.operations.metrics`)
- `resolve_device` -> `place` (`scmle.models.deeplearning.engines`, `scmle.models.deeplearning.jepa_engine`)
- `RetryExhaustedError` -> `RetryError` (`scmle.core.retry`, `scmle.data.readers.connectors`)
- `row_losses` -> `penalize` (`scmle.models.deeplearning.engines`)
- `row_weights` -> `weighting` (`scmle.models.deeplearning.engines`)
- `RunState` -> `Progress` (`scmle.core.state`, `scmle.runners.base`, `scmle.workflow.executor`)
- `samples_for` -> `sieve` (`scmle.data.modalities.audio`, `scmle.data.modalities.image`, `scmle.data.modalities.video`)
- `save_checkpoint` -> `stash` (`scmle.data.store.processing`, `scmle.models.deeplearning.estimators`, `scmle.models.deeplearning.jepa`, `scmle.workflow.executor`)
- `send_json` -> `transmit` (`scmle.deploy.mocks`, `scmle.inference.modality_serving`, `scmle.inference.serving`)
- `split_temporal` -> `cutover` (`scmle.data.modalities.geospatial`, `scmle.data.modalities.video`)
- `start_run` -> `commence` (`scmle.experimentation.stores`, `scmle.integrations.mlflow_store`)
- `state_path` -> `statefile` (`scmle.governance.lifecycle`, `scmle.governance.loop`)
- `stratify_labels` -> `stratifier` (`scmle.data.splitting.splitters`)
- `supports_modality` -> `accommodates` (`scmle.contracts.capabilities`, `scmle.models.deeplearning.contracts`)
- `TemporalSplit` -> `Chronology` (`scmle.data.modalities.geospatial`, `scmle.data.modalities.graph`, `scmle.data.modalities.video`, `scmle.data.splitting.splitters`)
- `tipping_point` -> `tipover` (`scmle.data.detectors.missingness`, `scmle.data.framing.questions`)
- `to_float` -> `floating` (`scmle.data.validation.columns`, `scmle.inference.parity`)
- `to_object` -> `objectify` (`scmle.data.validation.columns`, `scmle.inference.parity`)
- `unsigned_dict` -> `preimage` (`scmle.contracts.evidence`, `scmle.deploy.record`, `scmle.governance.attestation`, `scmle.governance.deployment_ledger`, `scmle.governance.registry`, `scmle.governance.review`, `scmle.models.modality_lifecycle`)
- `update_run` -> `revise` (`scmle.experimentation.stores`, `scmle.integrations.mlflow_store`)
- `update_spent` -> `expend` (`scmle.data.ledger.online_fdr`)
- `validate_baseline_covariates` -> `pretreat` (`scmle.evaluation.longitudinal`, `scmle.evaluation.sequential`)
- `validate_calibration` -> `temper` (`scmle.contracts.evaluation`, `scmle.governance.escalation`)
- `validate_checkpoint` -> `rebind` (`scmle.data.readers.connectors`, `scmle.data.readers.incremental`, `scmle.data.readers.streaming`)
- `validate_digest` -> `assay` (`scmle.contracts.explanations`, `scmle.data.catalog`, `scmle.data.readers.streaming`)
- `validate_identity` -> `identify` (`scmle.artifacts.reproducibility`, `scmle.contracts.explanations`, `scmle.core.stages`, `scmle.data.identification.run`, `scmle.data.readers.tabular`, `scmle.features.feature_graph`, `scmle.governance.registry`, `scmle.inference.modality_serving`, `scmle.inference.serving`, `scmle.models.modality_lifecycle`)
- `validate_text` -> `sanitize` (`scmle.contracts.evaluation`, `scmle.contracts.explanations`, `scmle.data.readers.tabular`, `scmle.deploy.mocks`)
- `validate_time_order` -> `chronologize` (`scmle.evaluation.longitudinal`, `scmle.evaluation.sequential`)
- `verdict_of` -> `arbitrate` (`scmle.data.identification.run`, `scmle.data.ingest.joins`, `scmle.evaluation.bias_variance`)
- `write_pending_acknowledgement` -> `earmark` (`scmle.data.readers.incremental`, `scmle.data.readers.streaming`)

## Later single-definition renames

- `CachedPredictions` -> `Cache` (`scmle.evaluation.diagnostics`)
- `check_prepared_rows` -> `screen` (`scmle.evaluation.parameter_estimation`)
- `check_problems` -> `vet` (`scmle.deploy.gate`)
- `CommitLedger` -> `Journal` (`scmle.data.readers.streaming`)
- `CorruptObjectError` -> `MismatchError` (`scmle.data.store.objectstore`)
- `EvidenceOutcome` -> `Outcome` (`scmle.contracts.reliability`)
- `LifecycleOutcome` -> `Verdict` (`scmle.governance.lifecycle`)
- `observation_from_dict` -> `rebuild` (`scmle.deploy.release`)
- `parse_report` -> `interpret` (`scmle.deploy.vuln_gate`)
- `parse_traceparent` -> `extract` (`scmle.operations.logs`)
- `profile_catalog` -> `inventory` (`scmle.data.ingest.profile`)
- `register_run` -> `enlist` (`scmle.governance.lifecycle`)
- `ReleaseReadinessSummary` -> `Scorecard` (`scmle.evaluation.release`)
- `ReplyRefused` -> `RefusalError` (`scmle.governance.loop`)
- `require_keys` -> `require` (`scmle.data.robustness.report`)
- `roll_back` -> `rewind` (`scmle.governance.rollout_hook`)
- `side_of` -> `allot` (`scmle.data.readers.streaming`)
- `validate_sink_receipt` -> `attest` (`scmle.data.readers.streaming`)
- `write_document` -> `persist` (`scmle.deploy.attest`)

## Module moves

Modules moved between packages by the layer map (`scripts/layers.toml`, register phase 3). Each entry is `old -> new`; the names inside a module are unchanged.
- `scmle.core.randomness` -> `scmle.runtime.randomness`
- `scmle.core.retry` -> `scmle.runtime.retry`
- `scmle.core.limits` -> `scmle.runtime.limits`
- `scmle.core.ipc` -> `scmle.runtime.ipc`
- `scmle.core.resource_observation` -> `scmle.runtime.resource_observation`
- `scmle.core.state` -> `scmle.runtime.state`
- `scmle.core.config` -> `scmle.runtime.config`
- `scmle.core.scheduler` -> `scmle.runtime.scheduler`
- `scmle.core.budget` -> `scmle.runtime.budget`
- `scmle.core.logs` -> `scmle.runtime.logs`
- `scmle.integrations.ray_backend` -> `scmle.runtime.ray_backend`
- `scmle.models.deeplearning.worker` -> `scmle.runtime.worker`
- `scmle.data.store.objectstore` -> `scmle.storage.objectstore`
- `scmle.data.store.conformance` -> `scmle.storage.conformance`
- `scmle.experimentation.stores` -> `scmle.storage.stores`
- `scmle.integrations.mlflow_store` -> `scmle.storage.mlflow_store`
- `scmle.features.feature_graph` -> `scmle.data.feature_graph`
- `scmle.monitoring.reference` -> `scmle.data.reference`
- `scmle.data.curation.transformers` -> `scmle.data.transformers`
- `scmle.data.curation.embedding` -> `scmle.data.embedding`
- `scmle.data.curation` -> `scmle.preparation`
- `scmle.sampling.pseudo_labeling` -> `scmle.preparation.pseudo_labeling`
- `scmle.sampling.resampling` -> `scmle.preparation.resampling`
- `scmle.sampling.strategies` -> `scmle.preparation.strategies`
- `scmle.sampling.synthesis` -> `scmle.preparation.synthesis`
- `scmle.models.weighting` -> `scmle.preparation.weighting`
- `scmle.models.wrappers` -> `scmle.preparation.wrappers`
- `scmle.models.forecasting.estimators` -> `scmle.preparation.forecasters`
- `scmle.models.multitarget.wrapper` -> `scmle.preparation.multitarget`
- `scmle.models.ranking.wrapper` -> `scmle.preparation.ranking`
- `scmle.models.survival.wrapper` -> `scmle.preparation.survival`
- `scmle.models.uplift.wrapper` -> `scmle.preparation.uplift`
- `scmle.data.ledger` -> `scmle.assurance.ledger`
- `scmle.data.charter` -> `scmle.assurance.charter`
- `scmle.data.detectors` -> `scmle.assurance.detectors`
- `scmle.data.admissibility` -> `scmle.assurance.admissibility`
- `scmle.data.custody` -> `scmle.assurance.custody`
- `scmle.governance.vault` -> `scmle.assurance.custody.vault`
- `scmle.data.framing` -> `scmle.assurance.framing`
- `scmle.data.ingest` -> `scmle.assurance.ingest`
- `scmle.data.robustness` -> `scmle.assurance.robustness`
- `scmle.evaluation.coverage_run` -> `scmle.assurance.coverage_run`
- `scmle.evaluation.coverage_slices` -> `scmle.assurance.coverage_slices`
- `scmle.evaluation.coverage_confirm` -> `scmle.assurance.coverage_confirm`
- `scmle.data.identification` -> `scmle.causal.identification`
- `scmle.core.causal_claim` -> `scmle.causal.claim`
- `scmle.core.decision_reports` -> `scmle.decision.reports`
- `scmle.api.results` -> `scmle.artifacts.results`
- `scmle.core` -> `scmle.pipeline`
- `scmle.experimentation.trials` -> `scmle.pipeline.trials`
- `scmle.experimentation.tuning` -> `scmle.pipeline.tuning`
- `scmle.experimentation.ensemble_search` -> `scmle.pipeline.ensemble_search`
- `scmle.experimentation.strategy_search` -> `scmle.pipeline.strategy_search`
- `scmle.intelligence.fingerprint` -> `scmle.pipeline.fingerprint`
- `scmle.intelligence.knowledge` -> `scmle.pipeline.knowledge`
- `scmle.intelligence.planner` -> `scmle.pipeline.planner`
- `scmle.intelligence.recommendations` -> `scmle.pipeline.recommendations`
- `scmle.data.profiling.profiler` -> `scmle.pipeline.profiler`
- `scmle.evaluation.suite` -> `scmle.pipeline.suite`
- `scmle.models.modality_lifecycle` -> `scmle.pipeline.modality_lifecycle`
- `scmle.inference.serving` -> `scmle.serving.server`
- `scmle.inference.modality_serving` -> `scmle.serving.modality`
- `scmle.deploy.runtime` -> `scmle.serving.runtime`
- `scmle.inference.packaging` -> `scmle.deploy.packaging`
- `scmle.inference.parity` -> `scmle.deploy.parity`
- `scmle.governance.release_state` -> `scmle.deploy.release_state`
- `scmle.governance.lifecycle` -> `scmle.operations.lifecycle`
- `scmle.governance.rollout_hook` -> `scmle.operations.rollout_hook`
- `scmle.deploy.demo` -> `scmle.rehearsal.demo`
- `scmle.operations.faults` -> `scmle.rehearsal.faults`
- `scmle.governance.local_faults` -> `scmle.rehearsal.local_faults`

## Splitter family (stage B phase 6)

The splitters became single nouns in one module, `scmle.data.splitting.splitters.splits`,
and the sealed test set moved to `lockbox`. The old names were removed (no aliases):

- `RandomSplit` -> `splits.Random`
- `StratifiedSplit` -> `splits.Stratified`
- `EventStratifiedSplit` -> `splits.Events`
- `TreatmentStratifiedSplit` -> `splits.Treatment`
- `GroupSplit` -> `splits.Group`
- `RollingSplit` -> `splits.Rolling`
- `ResidentTestSet` -> `lockbox.Resident`

## Name renames

- `scmle.assurance.admissibility.asof.Audit.as_of` -> `lead`
- `scmle.assurance.admissibility.asof.Audit.log_check` -> `tally`
- `scmle.assurance.admissibility.asof.point_in_time` -> `recall`
- `scmle.assurance.admissibility.asof.to_seconds` -> `convert`
- `scmle.assurance.admissibility.dag.Dag.adjustment_set` -> `deconfound`
- `scmle.assurance.admissibility.dag.Dag.from_artifact` -> `restore`
- `scmle.assurance.admissibility.independence.Falsification.dag_hash` -> `digest`
- `scmle.assurance.admissibility.independence.Falsification.skipped_nodes` -> `nodes`
- `scmle.assurance.admissibility.independence.Independence.skipped_strata` -> `strata`
- `scmle.assurance.admissibility.independence.run_test` -> `test`
- `scmle.assurance.admissibility.leakage.code_digest` -> `fingerprint`
- `scmle.assurance.admissibility.leakage.conditional.Conditional.keeps_signal` -> `signal`
- `scmle.assurance.admissibility.leakage.conditional.Conditional.null_mean` -> `null`
- `scmle.assurance.admissibility.leakage.conditional.strata_labels` -> `stratify`
- `scmle.assurance.admissibility.leakage.fitting.lower_bound` -> `hedge`
- `scmle.assurance.admissibility.leakage.fitting.out_of_fold` -> `predict`
- `scmle.assurance.admissibility.leakage.fitting.permute_within` -> `permute`
- `scmle.assurance.admissibility.leakage.missingness.Missingness.cramers_v` -> `association`
- `scmle.assurance.admissibility.leakage.missingness.Missingness.n_missing` -> `missing`
- `scmle.assurance.admissibility.leakage.missingness.cramers_v` -> `associate`
- `scmle.assurance.admissibility.leakage.missingness.missingness_test` -> `test`
- `scmle.assurance.admissibility.leakage.settings.Config.association_ceiling` -> `ceiling`
- `scmle.assurance.admissibility.leakage.settings.Config.min_rows` -> `minimum`
- `scmle.assurance.admissibility.leakage.settings.Config.n_strata` -> `strata`
- `scmle.assurance.admissibility.leakage.settings.Config.run_seed` -> `seed`
- `scmle.assurance.admissibility.leakage.settings.Config.skill_ceiling` -> `skill`
- `scmle.assurance.admissibility.leakage.skill.Skill.low_power` -> `power`
- `scmle.assurance.admissibility.leakage.skill.Skill.lower_bound` -> `floor`
- `scmle.assurance.admissibility.leakage.skill.Skill.null_mean` -> `null`
- `scmle.assurance.admissibility.provenance.parse_date` -> `parse`
- `scmle.assurance.admissibility.qualify.Qualification.f5_store` -> `store`
- `scmle.assurance.admissibility.qualify.Qualification.leakage_gate` -> `gate`
- `scmle.assurance.admissibility.qualify.load_store` -> `load`
- `scmle.assurance.admissibility.reconciliation.Item.source_name` -> `origin`
- `scmle.assurance.admissibility.reconciliation.Verdict.residual_gap` -> `residual`
- `scmle.assurance.admissibility.rules.Admissibility.adjustment_set` -> `adjustment`
- `scmle.assurance.admissibility.rules.build_table` -> `build`
- `scmle.assurance.admissibility.screen.association.purity_statistic` -> `assay`
- `scmle.assurance.admissibility.screen.code_digest` -> `fingerprint`
- `scmle.assurance.admissibility.screen.fitting.Problem.total_squares` -> `total`
- `scmle.assurance.admissibility.screen.fitting.oof_fit` -> `fit`
- `scmle.assurance.admissibility.screen.fitting.skill_bound` -> `temper`
- `scmle.assurance.admissibility.screen.fitting.skill_statistic` -> `quantify`
- `scmle.assurance.admissibility.screen.hypotheses.Pending.uses_binned` -> `binned`
- `scmle.assurance.admissibility.screen.permutation.draw_permutations` -> `draw`
- `scmle.assurance.admissibility.screen.planning.load_store` -> `load`
- `scmle.assurance.admissibility.screen.report.Finding.lower_bound` -> `lower`
- `scmle.assurance.charter.causal.Question.check_repeats` -> `check`
- `scmle.assurance.charter.contracts.parts.AnalysisEstimand` -> `Estimand`
- `scmle.assurance.charter.contracts.parts.SetSizes` -> `Sizes`
- `scmle.assurance.charter.contracts.specification.AnalysisCharter` -> `Charter`
- `scmle.assurance.charter.contracts.specification.AnalysisCharter.charter_hash` -> `digest`
- `scmle.assurance.charter.decision.open_unit` -> `confine`
- `scmle.assurance.charter.feasibility.mde_mean` -> `detect`
- `scmle.assurance.charter.feasibility.open_unit` -> `confine`
- `scmle.assurance.charter.feasibility.positive_delta` -> `require`
- `scmle.assurance.charter.feasibility.z_sum` -> `combine`
- `scmle.assurance.charter.ingest.TableTotals` -> `Totals`
- `scmle.assurance.charter.sealing.Verified.charter_hash` -> `digest`
- `scmle.assurance.charter.sealing.check_format` -> `check`
- `scmle.assurance.charter.sealing.read_verified` -> `read`
- `scmle.assurance.coverage_confirm.not_evaluated` -> `abstain`
- `scmle.assurance.coverage_run.claim_document` -> `claim`
- `scmle.assurance.coverage_run.declared_slices` -> `declare`
- `scmle.assurance.coverage_run.run_report` -> `report`
- `scmle.assurance.coverage_slices.FlagGate` -> `Gate`
- `scmle.assurance.coverage_slices.FlagGate.min_rows` -> `rows`
- `scmle.assurance.coverage_slices.flag_gate` -> `flag`
- `scmle.assurance.custody.carve.Carve.confirmation_ids` -> `confirmation`
- `scmle.assurance.custody.carve.Carve.embargo_ids` -> `embargo`
- `scmle.assurance.custody.carve.Carve.exploration_ids` -> `exploration`
- `scmle.assurance.custody.manifest.Manifest.verify_rows` -> `verify`
- `scmle.assurance.custody.merkle.merkle_root` -> `fold`
- `scmle.assurance.custody.merkle.row_hash` -> `digest`
- `scmle.assurance.custody.sealed.Locker.set_id` -> `identifier`
- `scmle.assurance.custody.sealed.View.manifest_sha256` -> `digest`
- `scmle.assurance.custody.sealed.binding_digest` -> `digest`
- `scmle.assurance.detectors.certificates.Certification.certified_defect_types` -> `certified`
- `scmle.assurance.detectors.certificates.Store.by_key` -> `index`
- `scmle.assurance.detectors.duplicates.Duplicates.label_conflicts` -> `conflicts`
- `scmle.assurance.detectors.duplicates.Duplicates.near_extra` -> `near`
- `scmle.assurance.detectors.duplicates.duplicate_flags` -> `flag`
- `scmle.assurance.detectors.duplicates.near_flags` -> `approximate`
- `scmle.assurance.detectors.hashing.code_hash` -> `fingerprint`
- `scmle.assurance.detectors.hashing.corpus_hash` -> `checksum`
- `scmle.assurance.detectors.hashing.hash_source` -> `digest`
- `scmle.assurance.detectors.hashing.require_digest` -> `require`
- `scmle.assurance.detectors.intervals.wilson_interval` -> `bound`
- `scmle.assurance.detectors.labels.Noise.confident_learning` -> `candidates`
- `scmle.assurance.detectors.labels.Noise.input_rows` -> `received`
- `scmle.assurance.detectors.labels.Noise.rows_checked` -> `checked`
- `scmle.assurance.detectors.labels.Noise.sampling_bound` -> `bound`
- `scmle.assurance.detectors.missingness.Missingness.input_rows` -> `received`
- `scmle.assurance.detectors.missingness.Missingness.mcar_rejected` -> `rejected`
- `scmle.assurance.detectors.missingness.Missingness.rows_checked` -> `checked`
- `scmle.assurance.detectors.missingness.fit_one` -> `fit`
- `scmle.assurance.detectors.missingness.indicator_model_test` -> `predict`
- `scmle.assurance.detectors.missingness.make_imputer` -> `provision`
- `scmle.assurance.detectors.missingness.normal_scores` -> `normalize`
- `scmle.assurance.detectors.outliers.Pedigree.extremes_possible` -> `possible`
- `scmle.assurance.detectors.outliers.Pedigree.instrument_range` -> `instrument`
- `scmle.assurance.detectors.outliers.Pedigree.population_range` -> `population`
- `scmle.assurance.detectors.outliers.robust_z` -> `standardize`
- `scmle.assurance.detectors.pipeline.Findings.recode_log` -> `log`
- `scmle.assurance.detectors.registry.Identity.code_hash` -> `digest`
- `scmle.assurance.detectors.registry.Identity.defect_types` -> `types`
- `scmle.assurance.detectors.registry.Identity.detector_id` -> `key`
- `scmle.assurance.framing.baseline.Registration.registration_hash` -> `digest`
- `scmle.assurance.framing.baseline.selective_labels` -> `screen`
- `scmle.assurance.framing.claim.source_ceiling` -> `cap`
- `scmle.assurance.framing.costs.Tariff.c_fn` -> `miss`
- `scmle.assurance.framing.costs.Tariff.c_fp` -> `alarm`
- `scmle.assurance.framing.costs.Tariff.model_hash` -> `digest`
- `scmle.assurance.framing.costs.decision_curve` -> `trace`
- `scmle.assurance.framing.costs.expected_cost` -> `price`
- `scmle.assurance.framing.draft.records.Draft.open_items` -> `pending`
- `scmle.assurance.framing.feasibility.Verdict.design_effect` -> `deff`
- `scmle.assurance.framing.feasibility.Verdict.n_effective` -> `effective`
- `scmle.assurance.framing.feasibility.Verdict.n_required` -> `required`
- `scmle.assurance.framing.feasibility.Verdict.s_d` -> `deviation`
- `scmle.assurance.framing.feasibility.Verdict.s_d_interval` -> `interval`
- `scmle.assurance.framing.questions.Question.tipping_value` -> `tipping`
- `scmle.assurance.framing.refusal.Calibration.n_calibration` -> `calibration`
- `scmle.assurance.framing.refusal.Replayer.model_id` -> `model`
- `scmle.assurance.framing.refusal.Sampler.model_id` -> `model`
- `scmle.assurance.framing.refusal.samples_hash` -> `digest`
- `scmle.assurance.ingest.asof_view.Timing.delta_rec_days` -> `delay`
- `scmle.assurance.ingest.asof_view.Timing.known_column` -> `recorded`
- `scmle.assurance.ingest.asof_view.Timing.log_check` -> `check`
- `scmle.assurance.ingest.asof_view.View.event_time` -> `time`
- `scmle.assurance.ingest.asof_view.to_days` -> `convert`
- `scmle.assurance.ingest.budget.Budget.max_queries` -> `queries`
- `scmle.assurance.ingest.budget.Budget.max_rows_scanned` -> `scanned`
- `scmle.assurance.ingest.budget.Budget.max_seconds` -> `seconds`
- `scmle.assurance.ingest.declared.reconcile_source` -> `survey`
- `scmle.assurance.ingest.entities.resolution.Quality.false_group_pairs` -> `spurious`
- `scmle.assurance.ingest.entities.resolution.Quality.grouped_pairs` -> `pairs`
- `scmle.assurance.ingest.entities.resolution.Quality.link_recall` -> `recall`
- `scmle.assurance.ingest.entities.resolution.Quality.link_recall_interval` -> `interval`
- `scmle.assurance.ingest.entities.resolution.Quality.pair_completeness` -> `completeness`
- `scmle.assurance.ingest.entities.resolution.Quality.true_pairs` -> `matches`
- `scmle.assurance.ingest.entities.resolution.Resolution.reduction_ratio` -> `reduction`
- `scmle.assurance.ingest.entities.resolution.Resolution.skipped_blocks` -> `blocks`
- `scmle.assurance.ingest.entities.resolution.Resolution.t_group` -> `group`
- `scmle.assurance.ingest.entities.sampling.stratified_estimate` -> `appraise`
- `scmle.assurance.ingest.grain.Candidate.null_rate` -> `nulls`
- `scmle.assurance.ingest.grain.Candidate.small_n` -> `small`
- `scmle.assurance.ingest.grain.Scan.eps_null` -> `null`
- `scmle.assurance.ingest.grain.Scan.levels_done` -> `done`
- `scmle.assurance.ingest.grain.UnitVerdict` -> `Verdict`
- `scmle.assurance.ingest.grain.UnitVerdict.unit_columns` -> `columns`
- `scmle.assurance.ingest.grain.unit_verdict` -> `judge`
- `scmle.assurance.ingest.joins.Link.child_distinct` -> `distinct`
- `scmle.assurance.ingest.joins.Link.name_support` -> `named`
- `scmle.assurance.ingest.joins.many_to_many` -> `overlap`
- `scmle.assurance.ingest.plan.Config.eps_fk` -> `orphans`
- `scmle.assurance.ingest.plan.Config.eps_key` -> `violation`
- `scmle.assurance.ingest.plan.Config.eps_null` -> `null`
- `scmle.assurance.ingest.plan.Config.max_key_size` -> `width`
- `scmle.assurance.ingest.plan.Config.target_table` -> `target`
- `scmle.assurance.ingest.plan.Plan.run_all` -> `execute`
- `scmle.assurance.ingest.plan.Plan.run_dir` -> `directory`
- `scmle.assurance.ingest.plan.Plan.run_profile` -> `profile`
- `scmle.assurance.ingest.profile.Aggregates.non_null` -> `present`
- `scmle.assurance.ingest.reconcile.Cardinality.left_rows` -> `rows`
- `scmle.assurance.ingest.reconcile.Cardinality.output_rows` -> `output`
- `scmle.assurance.ingest.reconcile.Report.not_reconciled` -> `unreconciled`
- `scmle.assurance.ingest.reconcile.code_digest` -> `fingerprint`
- `scmle.assurance.ingest.synthesize.grammar.Feature.window_days` -> `window`
- `scmle.assurance.ingest.synthesize.grammar.Nest.mid_id` -> `link`
- `scmle.assurance.ingest.synthesize.grammar.Source.target_key` -> `anchor`
- `scmle.assurance.ingest.synthesize.grammar.nested_features` -> `nest`
- `scmle.assurance.ingest.synthesize.selection.Selection.declared_family_size` -> `family`
- `scmle.assurance.ledger.bivariate.code_hash` -> `fingerprint`
- `scmle.assurance.ledger.bivariate.run_statistic` -> `calculate`
- `scmle.assurance.ledger.budget.ConfirmationBudget` -> `Confirmation`
- `scmle.assurance.ledger.budget.DecisionBudget` -> `Decision`
- `scmle.assurance.ledger.budget.ErrorBudget` -> `Alpha`
- `scmle.assurance.ledger.budget.ExplorationBudget` -> `Exploration`
- `scmle.assurance.ledger.budget.confirmation_alpha` -> `allot`
- `scmle.assurance.ledger.budget.parse_fraction` -> `parse`
- `scmle.assurance.ledger.budget.start_rollback_monitor` -> `watch`
- `scmle.assurance.ledger.confirm.evaluation.default_encoding` -> `encode`
- `scmle.assurance.ledger.confirm.evaluation.stage_two_record` -> `account`
- `scmle.assurance.ledger.confirm.records.Commitment.claim_id` -> `identifier`
- `scmle.assurance.ledger.confirm.records.Confirmation.alpha_confirm` -> `confirm`
- `scmle.assurance.ledger.confirm.records.Confirmation.custody_head` -> `head`
- `scmle.assurance.ledger.confirm.records.Confirmation.stage_two` -> `second`
- `scmle.assurance.ledger.controls.block_labels` -> `block`
- `scmle.assurance.ledger.controls.interval_coverage` -> `cover`
- `scmle.assurance.ledger.controls.permute_within` -> `permute`
- `scmle.assurance.ledger.controls.quantile_index` -> `rank`
- `scmle.assurance.ledger.controls.resampling_control` -> `control`
- `scmle.assurance.ledger.explore.Plan.target_kind` -> `task`
- `scmle.assurance.ledger.explore.run_exploration` -> `explore`
- `scmle.assurance.ledger.explore.target_kind` -> `classify`
- `scmle.assurance.ledger.governed.Explored.run_dir` -> `directory`
- `scmle.assurance.ledger.governed.run_governed` -> `govern`
- `scmle.assurance.ledger.governed.strata_labels` -> `stratify`
- `scmle.assurance.ledger.ledger.chain.Chain.apply_open` -> `apply`
- `scmle.assurance.ledger.ledger.chain.Chain.apply_result` -> `replay`
- `scmle.assurance.ledger.ledger.chain.Chain.survivor_set` -> `remaining`
- `scmle.assurance.ledger.ledger.journal.Ledger.record_diagnostic` -> `inspect`
- `scmle.assurance.ledger.ledger.records.Hypothesis.hypothesis_id` -> `identifier`
- `scmle.assurance.ledger.ledger.records.Outcome.hypothesis_id` -> `hypothesis`
- `scmle.assurance.ledger.ledger.records.Selection.hypothesis_ids` -> `hypotheses`
- `scmle.assurance.ledger.multiplicity.step_down` -> `ratchet`
- `scmle.assurance.robustness.coverage.Cell.deployment_share` -> `deployment`
- `scmle.assurance.robustness.forward.forward_check` -> `check`
- `scmle.assurance.robustness.html_report.shift_section` -> `depict`
- `scmle.assurance.robustness.multiverse.Grid.declaration_sha256` -> `digest`
- `scmle.assurance.robustness.multiverse.declaration_sha256` -> `fingerprint`
- `scmle.assurance.robustness.multiverse.run_grid` -> `sweep`
- `scmle.assurance.robustness.qualify.Robustness.c2st_gate` -> `classifier`
- `scmle.assurance.robustness.qualify.Robustness.mmd_gate` -> `kernel`
- `scmle.assurance.robustness.qualify.Robustness.rule_note` -> `note`
- `scmle.assurance.robustness.qualify.Robustness.stability_gate` -> `gate`
- `scmle.assurance.robustness.report.shift_report` -> `report`
- `scmle.assurance.robustness.report.validate_shift` -> `validate`
- `scmle.assurance.robustness.shift.Drift.low_counts` -> `sparse`
- `scmle.assurance.robustness.shift.code_digest` -> `fingerprint`
- `scmle.assurance.robustness.shift.design_matrix` -> `embed`
- `scmle.assurance.robustness.shift.mmd_test` -> `distinguish`
- `scmle.assurance.robustness.stability.assessment.assess_finding` -> `assess`
- `scmle.assurance.robustness.stability.assessment.code_digest` -> `fingerprint`
- `scmle.assurance.robustness.stability.estimation.Thresholds.q_min` -> `exclusion`
- `scmle.assurance.robustness.stability.estimation.Thresholds.s_min` -> `agreement`
- `scmle.assurance.robustness.stability.permutation.Curve.median_abs_effect` -> `median`
- `scmle.assurance.robustness.stability.permutation.Curve.share_significant` -> `significant`
- `scmle.data.catalog.canon.canonical_collection` -> `convert`
- `scmle.data.catalog.canon.digest_value` -> `fingerprint`
- `scmle.data.catalog.identity.Source.source_identity` -> `identity`
- `scmle.data.catalog.inspection.Observation.content_identity` -> `identity`
- `scmle.data.catalog.inspection.Observation.data_kind` -> `kind`
- `scmle.data.catalog.inspection.Observation.release_blockers` -> `blockers`
- `scmle.data.catalog.inspection.Observation.sample_count` -> `samples`
- `scmle.data.catalog.inspection.frame_content` -> `extract`
- `scmle.data.catalog.manifest.Catalog.catalog_digest` -> `digest`
- `scmle.data.catalog.manifest.Catalog.from_data` -> `observe`
- `scmle.data.catalog.manifest.Catalog.read_verified` -> `read`
- `scmle.data.feature_graph.history.Temporal.group_column` -> `group`
- `scmle.data.feature_graph.history.Temporal.time_column` -> `timestamp`
- `scmle.data.feature_graph.registry.validate_graph` -> `validate`
- `scmle.data.feature_graph.sequences.ExpandingMean` -> `Mean`
- `scmle.data.modalities.audio.dataset.Dataset.content_hash` -> `digest`
- `scmle.data.modalities.audio.dataset.Dataset.prepare_features` -> `prepare`
- `scmle.data.modalities.audio.evidence.Features.feature_names` -> `names`
- `scmle.data.modalities.audio.evidence.Features.frames_observed` -> `observed`
- `scmle.data.modalities.audio.evidence.Features.frames_truncated` -> `truncated`
- `scmle.data.modalities.audio.evidence.Features.to_numpy` -> `materialize`
- `scmle.data.modalities.audio.metadata.Metadata.duration_seconds` -> `seconds`
- `scmle.data.modalities.audio.metadata.Transcript.provider_version` -> `version`
- `scmle.data.modalities.audio.sample.Sample.byte_size` -> `size`
- `scmle.data.modalities.audio.sample.Sample.encoded_bytes` -> `encoded`
- `scmle.data.modalities.audio.sample.Sample.from_bytes` -> `decode`
- `scmle.data.modalities.audio.sample.Sample.group_id` -> `group`
- `scmle.data.modalities.audio.sample.canonical_source` -> `identify`
- `scmle.data.modalities.audio.wav.wav_payload_from_pcm` -> `encode`
- `scmle.data.modalities.curation.Curation.quality_findings` -> `findings`
- `scmle.data.modalities.curation.Curation.release_ready` -> `release`
- `scmle.data.modalities.curation.Curation.sample_count` -> `samples`
- `scmle.data.modalities.curation.Curation.unresolved_blocking_findings` -> `blockers`
- `scmle.data.modalities.curation.Datasheet.from_report` -> `draft`
- `scmle.data.modalities.curation.Datasheet.intended_use` -> `use`
- `scmle.data.modalities.curation.Datasheet.sample_count` -> `samples`
- `scmle.data.modalities.curation.conflicting_label_groups` -> `conflict`
- `scmle.data.modalities.curation.dataset_hash` -> `digest`
- `scmle.data.modalities.curation.label_counts` -> `tally`
- `scmle.data.modalities.document.dataset.Dataset.content_hash` -> `digest`
- `scmle.data.modalities.document.dataset.Dataset.duplicate_groups` -> `group`
- `scmle.data.modalities.document.elements.Citation.document_id` -> `document`
- `scmle.data.modalities.document.elements.Citation.page_number` -> `page`
- `scmle.data.modalities.document.elements.Citation.source_uri` -> `uri`
- `scmle.data.modalities.document.elements.Layout.ocr_confidence` -> `confidence`
- `scmle.data.modalities.document.elements.Layout.provider_version` -> `version`
- `scmle.data.modalities.document.elements.Layout.table_count` -> `tables`
- `scmle.data.modalities.document.reader.Reader.layout_reader` -> `reader`
- `scmle.data.modalities.document.reader.Reader.max_bytes` -> `limit`
- `scmle.data.modalities.document.reader.Reader.pdf_reader` -> `pdf`
- `scmle.data.modalities.document.report.Curation.citation_count` -> `citations`
- `scmle.data.modalities.document.report.Curation.document_count` -> `documents`
- `scmle.data.modalities.document.report.Curation.duplicate_groups` -> `duplicates`
- `scmle.data.modalities.document.report.Curation.max_characters` -> `characters`
- `scmle.data.modalities.document.report.Curation.max_tokens` -> `tokens`
- `scmle.data.modalities.document.report.Curation.release_ready` -> `release`
- `scmle.data.modalities.document.report.Curation.sample_count` -> `samples`
- `scmle.data.modalities.document.report.Curation.source_traceability_coverage` -> `traceability`
- `scmle.data.modalities.document.report.Curation.table_element_count` -> `tables`
- `scmle.data.modalities.document.report.Curation.unresolved_blocking_findings` -> `blockers`
- `scmle.data.modalities.document.review.Layering.table_element_count` -> `tables`
- `scmle.data.modalities.document.sample.Sample.document_id` -> `identifier`
- `scmle.data.modalities.document.sample.Sample.size_bytes` -> `size`
- `scmle.data.modalities.document.sample.Sample.source_digest` -> `digest`
- `scmle.data.modalities.document.sample.Sample.source_uri` -> `uri`
- `scmle.data.modalities.document.sample.Split.document_ids` -> `index`
- `scmle.data.modalities.geospatial.dataset.Dataset.content_hash` -> `digest`
- `scmle.data.modalities.geospatial.dataset.Dataset.from_geojson` -> `parse`
- `scmle.data.modalities.geospatial.dataset.Dataset.spatial_join` -> `join`
- `scmle.data.modalities.geospatial.evidence.Autocorrelation.edge_count` -> `edges`
- `scmle.data.modalities.geospatial.evidence.Autocorrelation.feature_count` -> `features`
- `scmle.data.modalities.geospatial.evidence.Autocorrelation.neighbor_count` -> `neighbors`
- `scmle.data.modalities.geospatial.evidence.Autocorrelation.permutation_count` -> `permutations`
- `scmle.data.modalities.geospatial.evidence.Features.to_numpy` -> `materialize`
- `scmle.data.modalities.geospatial.evidence.Join.comparison_count` -> `comparisons`
- `scmle.data.modalities.geospatial.evidence.Join.comparison_limit` -> `limit`
- `scmle.data.modalities.geospatial.evidence.Join.match_count` -> `matched`
- `scmle.data.modalities.geospatial.evidence.Join.predicate_name` -> `predicate`
- `scmle.data.modalities.geospatial.evidence.Leakage.block_size` -> `block`
- `scmle.data.modalities.geospatial.evidence.Leakage.crossing_feature_ids` -> `crossing`
- `scmle.data.modalities.geospatial.evidence.Leakage.feature_block_counts` -> `blocks`
- `scmle.data.modalities.geospatial.evidence.Leakage.feature_count` -> `features`
- `scmle.data.modalities.geospatial.evidence.Leakage.max_blocks_per_feature` -> `spread`
- `scmle.data.modalities.geospatial.evidence.Leakage.truncated_feature_ids` -> `truncated`
- `scmle.data.modalities.geospatial.evidence.Match.left_feature_id` -> `left`
- `scmle.data.modalities.geospatial.evidence.Match.right_feature_id` -> `right`
- `scmle.data.modalities.geospatial.evidence.Profile.feature_count` -> `features`
- `scmle.data.modalities.geospatial.evidence.Profile.geometry_types` -> `geometries`
- `scmle.data.modalities.geospatial.evidence.Provenance.feature_count` -> `features`
- `scmle.data.modalities.geospatial.evidence.Provenance.transformer_name` -> `transformer`
- `scmle.data.modalities.geospatial.geometry.Placemark.content_hash` -> `digest`
- `scmle.data.modalities.geospatial.geometry.Placemark.feature_id` -> `identifier`
- `scmle.data.modalities.geospatial.geometry.Placemark.geometry_type` -> `kind`
- `scmle.data.modalities.geospatial.geometry.Placemark.observation_time` -> `time`
- `scmle.data.modalities.geospatial.geometry.canonical_observation_time` -> `timestamp`
- `scmle.data.modalities.geospatial.geometry.canonical_source` -> `identify`
- `scmle.data.modalities.geospatial.raster.Tile.byte_size` -> `size`
- `scmle.data.modalities.geospatial.raster.Tile.encoded_bytes` -> `encoded`
- `scmle.data.modalities.geospatial.raster.Tile.file_hash` -> `digest`
- `scmle.data.modalities.geospatial.raster.Tile.measured_nodata_fraction` -> `measure`
- `scmle.data.modalities.geospatial.raster.Tile.nodata_fraction` -> `nodata`
- `scmle.data.modalities.geospatial.raster.Tile.nodata_status` -> `status`
- `scmle.data.modalities.geospatial.raster.Tile.nodata_value` -> `sentinel`
- `scmle.data.modalities.geospatial.topology.Topology.prepare_features` -> `prepare`
- `scmle.data.modalities.geospatial.topology.Topology.spatial_autocorrelation` -> `autocorrelate`
- `scmle.data.modalities.graph.dataset.Dataset.feature_names` -> `features`
- `scmle.data.modalities.graph.dataset.Dataset.from_edge_file` -> `load`
- `scmle.data.modalities.graph.dataset.Dataset.source_uri` -> `uri`
- `scmle.data.modalities.graph.elements.Chronology.future_edges` -> `edges`
- `scmle.data.modalities.graph.elements.Chronology.train_edges` -> `past`
- `scmle.data.modalities.graph.elements.Edge.event_time` -> `time`
- `scmle.data.modalities.graph.elements.Node.node_id` -> `identifier`
- `scmle.data.modalities.graph.elements.Validation.error_codes` -> `codes`
- `scmle.data.modalities.graph.elements.Validation.is_valid` -> `valid`
- `scmle.data.modalities.graph.evidence.Connectivity.duplicate_edge_count` -> `duplicates`
- `scmle.data.modalities.graph.evidence.Connectivity.edge_count` -> `edges`
- `scmle.data.modalities.graph.evidence.Connectivity.self_loop_count` -> `loops`
- `scmle.data.modalities.graph.evidence.Degrees.feature_dimension` -> `dimension`
- `scmle.data.modalities.graph.evidence.Degrees.isolated_node_count` -> `isolated`
- `scmle.data.modalities.graph.evidence.Degrees.labeled_node_count` -> `labeled`
- `scmle.data.modalities.graph.evidence.Degrees.node_count` -> `nodes`
- `scmle.data.modalities.graph.evidence.Features.to_numpy` -> `materialize`
- `scmle.data.modalities.graph.evidence.Profile.component_count` -> `components`
- `scmle.data.modalities.graph.evidence.Profile.graph_identity` -> `identity`
- `scmle.data.modalities.graph.identity.graph_identity` -> `identify`
- `scmle.data.modalities.graph.preparation.prepare_features` -> `prepare`
- `scmle.data.modalities.graph.structure.Structure.node_ids` -> `identifiers`
- `scmle.data.modalities.graph.survey.Survey.profile_edges` -> `inspect`
- `scmle.data.modalities.image.dataset.Dataset.content_hash` -> `digest`
- `scmle.data.modalities.image.dataset.Dataset.sample_count` -> `size`
- `scmle.data.modalities.image.duplicates.Duplicates.near_duplicate_groups` -> `group`
- `scmle.data.modalities.image.evidence.Profile.dataset_count` -> `samples`
- `scmle.data.modalities.image.evidence.Profile.duplicate_count` -> `duplicates`
- `scmle.data.modalities.image.evidence.Profile.profiled_bytes` -> `size`
- `scmle.data.modalities.image.evidence.Profile.profiled_count` -> `profiled`
- `scmle.data.modalities.image.evidence.Profile.unique_content_count` -> `unique`
- `scmle.data.modalities.image.failures.ImageValidationError` -> `ViolationError`
- `scmle.data.modalities.image.pixels.Pixels.encoded_bytes` -> `encoded`
- `scmle.data.modalities.image.sample.Augmentation.parent_source` -> `source`
- `scmle.data.modalities.image.sample.Sample.byte_size` -> `size`
- `scmle.data.modalities.image.sample.Sample.exif_tags` -> `tags`
- `scmle.data.modalities.image.sample.Sample.from_bytes` -> `parse`
- `scmle.data.modalities.image.sample.Sample.from_path` -> `load`
- `scmle.data.modalities.image.sample.Sample.group_id` -> `group`
- `scmle.data.modalities.image.sample.Sample.sensitive_metadata` -> `metadata`
- `scmle.data.modalities.image.sample.canonical_source` -> `identify`
- `scmle.data.modalities.video.dataset.Dataset.content_hash` -> `digest`
- `scmle.data.modalities.video.evidence.Features.feature_names` -> `names`
- `scmle.data.modalities.video.evidence.Features.sampled_frame_indices` -> `frames`
- `scmle.data.modalities.video.evidence.Features.to_numpy` -> `materialize`
- `scmle.data.modalities.video.sample.Metadata.audio_tracks` -> `tracks`
- `scmle.data.modalities.video.sample.Metadata.duration_seconds` -> `seconds`
- `scmle.data.modalities.video.sample.Metadata.frame_count` -> `frames`
- `scmle.data.modalities.video.sample.Metadata.frames_per_second` -> `rate`
- `scmle.data.modalities.video.sample.Metadata.sync_offset_seconds` -> `offset`
- `scmle.data.modalities.video.sample.Metadata.sync_tolerance_seconds` -> `tolerance`
- `scmle.data.modalities.video.sample.Profile.audio_tracks` -> `tracks`
- `scmle.data.modalities.video.sample.Profile.byte_size` -> `size`
- `scmle.data.modalities.video.sample.Profile.duration_seconds` -> `duration`
- `scmle.data.modalities.video.sample.Profile.frame_count` -> `frames`
- `scmle.data.modalities.video.sample.Profile.frames_per_second` -> `rate`
- `scmle.data.modalities.video.sample.Profile.observation_time` -> `time`
- `scmle.data.modalities.video.sample.Profile.sync_offset_seconds` -> `offset`
- `scmle.data.modalities.video.sample.Profile.sync_tolerance_seconds` -> `tolerance`
- `scmle.data.modalities.video.sample.Sample.byte_size` -> `size`
- `scmle.data.modalities.video.sample.Sample.encoded_bytes` -> `encoded`
- `scmle.data.modalities.video.sample.Sample.from_bytes` -> `decode`
- `scmle.data.modalities.video.sample.Sample.group_id` -> `group`
- `scmle.data.modalities.video.sample.Sample.observation_time` -> `time`
- `scmle.data.modalities.video.sample.VideoTemporalError` -> `TemporalError`
- `scmle.data.modalities.video.sample.canonical_observation_time` -> `timestamp`
- `scmle.data.modalities.video.sample.canonical_source` -> `identify`
- `scmle.data.profiling.label_noise.Noise.quality_evidence` -> `attest`
- `scmle.data.profiling.missingness.Finding.missing_rate` -> `missing`
- `scmle.data.profiling.representativeness.Representativeness.quality_evidence` -> `attest`
- `scmle.data.profiling.representativeness.assess_representativeness` -> `assess`
- `scmle.data.readers.connectors.adapter.Adapter.read_rows` -> `read`
- `scmle.data.readers.connectors.adapter.Adapter.retry_budget` -> `budget`
- `scmle.data.readers.connectors.adapter.Adapter.source_identity` -> `identity`
- `scmle.data.readers.connectors.adapter.Adapter.source_uri` -> `uri`
- `scmle.data.readers.connectors.adapter.Adapter.validate_limit` -> `validate`
- `scmle.data.readers.connectors.bucket.Bucket.decoder_name` -> `codec`
- `scmle.data.readers.connectors.bucket.Bucket.max_bytes` -> `limit`
- `scmle.data.readers.connectors.bucket.Bucket.read_bytes` -> `transport`
- `scmle.data.readers.connectors.bucket.Bucket.read_object` -> `fetch`
- `scmle.data.readers.connectors.bucket.Bucket.supported_schemes` -> `schemes`
- `scmle.data.readers.connectors.bucket.Payload.byte_size` -> `size`
- `scmle.data.readers.connectors.bucket.Payload.content_sha256` -> `digest`
- `scmle.data.readers.connectors.bucket.Payload.source_uri` -> `uri`
- `scmle.data.readers.connectors.database.DbApiConnector.connection_factory` -> `factory`
- `scmle.data.readers.connectors.database.DbApiConnector.read_only` -> `guarded`
- `scmle.data.readers.connectors.database.DbApiConnector.read_only_statement` -> `preamble`
- `scmle.data.readers.connectors.database.DbApiConnector.snapshot_query` -> `probe`
- `scmle.data.readers.connectors.database.DbApiConnector.snapshot_token` -> `snapshot`
- `scmle.data.readers.connectors.database.DbApiConnector.supported_schemes` -> `schemes`
- `scmle.data.readers.connectors.failure.ConnectorError.as_dict` -> `serialize`
- `scmle.data.readers.connectors.failure.ConnectorError.source_uri` -> `uri`
- `scmle.data.readers.connectors.failure.Retries.delay_seconds` -> `delay`
- `scmle.data.readers.connectors.failure.Retries.max_attempts` -> `attempts`
- `scmle.data.readers.connectors.failure.Retries.max_retries` -> `limit`
- `scmle.data.readers.connectors.failure.RetryError.last_error` -> `error`
- `scmle.data.readers.connectors.failure.SchemeError.supported_schemes` -> `schemes`
- `scmle.data.readers.connectors.filesystem.Filesystem.content_sha256` -> `digest`
- `scmle.data.readers.connectors.filesystem.Filesystem.supported_schemes` -> `schemes`
- `scmle.data.readers.connectors.lakehouse.Lakehouse.batch_reader` -> `reader`
- `scmle.data.readers.connectors.lakehouse.Lakehouse.read_batch` -> `accept`
- `scmle.data.readers.connectors.lakehouse.Lakehouse.supported_schemes` -> `schemes`
- `scmle.data.readers.connectors.layout.Columns.as_dict` -> `serialize`
- `scmle.data.readers.connectors.layout.Columns.from_frame` -> `infer`
- `scmle.data.readers.connectors.layout.Field.type_name` -> `kind`
- `scmle.data.readers.connectors.layout.Page.content_sha256` -> `digest`
- `scmle.data.readers.connectors.layout.Page.has_more` -> `more`
- `scmle.data.readers.connectors.locator.Bookmark.content_sha256` -> `digest`
- `scmle.data.readers.connectors.locator.Bookmark.source_identity` -> `identity`
- `scmle.data.readers.connectors.locator.source_identity` -> `identify`
- `scmle.data.readers.connectors.stream.StreamingObjectStoreConnector.chunk_bytes` -> `chunk`
- `scmle.data.readers.connectors.stream.StreamingObjectStoreConnector.max_record_bytes` -> `limit`
- `scmle.data.readers.connectors.stream.StreamingObjectStoreConnector.read_bytes` -> `fetch`
- `scmle.data.readers.connectors.stream.StreamingObjectStoreConnector.read_range` -> `transport`
- `scmle.data.readers.connectors.stream.StreamingObjectStoreConnector.size_bytes` -> `size`
- `scmle.data.readers.connectors.stream.StreamingObjectStoreConnector.supported_schemes` -> `schemes`
- `scmle.data.readers.incremental.consumer.Ingestor.consumer_group` -> `group`
- `scmle.data.readers.incremental.evidence.Ack.accepted_event_ids` -> `accepted`
- `scmle.data.readers.incremental.evidence.Ack.duplicate_event_ids` -> `duplicates`
- `scmle.data.readers.incremental.evidence.Ack.source_identity` -> `identity`
- `scmle.data.readers.incremental.evidence.Consumption.acknowledged_event_ids` -> `acknowledged`
- `scmle.data.readers.incremental.evidence.Consumption.consumer_group` -> `group`
- `scmle.data.readers.incremental.evidence.Consumption.source_identity` -> `identity`
- `scmle.data.readers.incremental.evidence.EventAcknowledgement` -> `Acknowledgement`
- `scmle.data.readers.incremental.sources.SequenceEventSource` -> `Replay`
- `scmle.data.readers.incremental.sources.SequenceEventSource.event_factory` -> `factory`
- `scmle.data.readers.incremental.sources.Source.late_data_policy` -> `lateness`
- `scmle.data.readers.incremental.sources.Source.read_events` -> `read`
- `scmle.data.readers.incremental.sources.Source.select_events` -> `select`
- `scmle.data.readers.incremental.sources.Source.source_identity` -> `identity`
- `scmle.data.readers.incremental.sources.Source.source_uri` -> `uri`
- `scmle.data.readers.incremental.sources.Stream.event_reader` -> `reader`
- `scmle.data.readers.incremental.sources.Stream.poll_events` -> `poll`
- `scmle.data.readers.incremental.sources.Stream.retry_budget` -> `budget`
- `scmle.data.readers.incremental.sources.Stream.supported_schemes` -> `schemes`
- `scmle.data.readers.incremental.store.Ledger.read_batch` -> `read`
- `scmle.data.readers.incremental.store.Ledger.source_identity` -> `identity`
- `scmle.data.readers.incremental.store.Ledger.write_atomically` -> `write`
- `scmle.data.readers.incremental.timeline.Batch.duplicate_event_ids` -> `duplicates`
- `scmle.data.readers.incremental.timeline.Batch.event_ids` -> `identities`
- `scmle.data.readers.incremental.timeline.Batch.has_more` -> `more`
- `scmle.data.readers.incremental.timeline.Batch.late_event_ids` -> `late`
- `scmle.data.readers.incremental.timeline.Batch.next_checkpoint` -> `checkpoint`
- `scmle.data.readers.incremental.timeline.Batch.source_identity` -> `identity`
- `scmle.data.readers.incremental.timeline.IncrementalError.source_uri` -> `uri`
- `scmle.data.readers.incremental.timeline.parse_timestamp` -> `parse`
- `scmle.data.readers.interchange.to_pandas` -> `frame`
- `scmle.data.readers.registry.Sources.from_json` -> `parse`
- `scmle.data.readers.sidecar.Sidecar.pending_acknowledgement_path` -> `pending`
- `scmle.data.readers.streaming.archive.Archive.read_batch` -> `read`
- `scmle.data.readers.streaming.archive.Archive.write_atomically` -> `write`
- `scmle.data.readers.streaming.consumer.Consumer.consumer_group` -> `group`
- `scmle.data.readers.streaming.failure.StreamingError.source_identity` -> `identity`
- `scmle.data.readers.streaming.feed.Feed.read_batch` -> `read`
- `scmle.data.readers.streaming.feed.Feed.snapshot_sha256` -> `digest`
- `scmle.data.readers.streaming.feed.Feed.source_identity` -> `identify`
- `scmle.data.readers.streaming.journal.Journal.commit_transaction` -> `commit`
- `scmle.data.readers.streaming.progress.Batch.batch_id` -> `key`
- `scmle.data.readers.streaming.progress.Batch.has_more` -> `more`
- `scmle.data.readers.streaming.progress.Batch.next_checkpoint` -> `checkpoint`
- `scmle.data.readers.streaming.progress.Batch.snapshot_sha256` -> `snapshot`
- `scmle.data.readers.streaming.progress.Batch.source_identity` -> `identity`
- `scmle.data.readers.streaming.progress.Batch.start_offset` -> `offset`
- `scmle.data.readers.streaming.progress.validate_timestamp` -> `validate`
- `scmle.data.readers.streaming.sampling.Totals.development_sample` -> `sample`
- `scmle.data.readers.streaming.sampling.row_hash` -> `scramble`
- `scmle.data.readers.streaming.transaction.Receipt.batch_id` -> `batch`
- `scmle.data.readers.streaming.transaction.Receipt.sink_receipt` -> `receipt`
- `scmle.data.readers.streaming.transaction.Receipt.source_identity` -> `identity`
- `scmle.data.readers.tabular.TableReader` -> `Reader`
- `scmle.data.readers.tabular.read_table` -> `read`
- `scmle.data.reference.CategoricalReference` -> `Frequencies`
- `scmle.data.reference.CategoricalReference.unseen_rate` -> `rate`
- `scmle.data.reference.Reference.missing_rate` -> `missing`
- `scmle.data.reference.Reference.noise_floor` -> `estimate`
- `scmle.data.splitting.duplicates.duplicate_groups` -> `group`
- `scmle.data.splitting.inner_cv.for_plan` -> `tailor`
- `scmle.data.splitting.splitters.partitions.Manifest.test_ids` -> `test`
- `scmle.data.splitting.splitters.partitions.Manifest.train_ids` -> `training`
- `scmle.data.splitting.splitters.partitions.Partition.dev_ids` -> `development`
- `scmle.data.splitting.splitters.partitions.Partition.test_ids` -> `test`
- `scmle.data.splitting.splitters.partitions.Partitioner.check_task` -> `check`
- `scmle.data.splitting.splitters.partitions.Partitioner.supported_tasks` -> `scope`
- `scmle.data.splitting.splitters.partitions.Split.dev_features` -> `features`
- `scmle.data.splitting.splitters.partitions.Split.dev_target` -> `target`
- `scmle.data.splitting.splitters.partitions.Split.locked_test` -> `test`
- `scmle.data.splitting.splitters.splits.Events.cross_validation_folds` -> `fold`
- `scmle.data.splitting.splitters.splits.Group.class_complete_folds` -> `fold`
- `scmle.data.splitting.splitters.splitter.Splitter.feature_columns` -> `select`
- `scmle.data.splitting.splitters.splitter.Splitter.strategy_name` -> `strategy`
- `scmle.data.splitting.splitters.temporal.Chronology.chronological_holdout` -> `withhold`
- `scmle.data.store.processing.Checkpoint.from_bytes` -> `decode`
- `scmle.data.store.processing.Checkpoint.to_bytes` -> `encode`
- `scmle.data.store.processing.IncrementalProcessor` -> `Processor`
- `scmle.data.store.processing.IncrementalProcessor.before_commit` -> `hook`
- `scmle.data.store.processing.IncrementalProcessor.break_lock` -> `lock`
- `scmle.data.store.processing.IncrementalProcessor.input_prefix` -> `prefix`
- `scmle.data.store.processing.IncrementalProcessor.lock_key` -> `guard`
- `scmle.data.store.processing.IncrementalProcessor.output_prefix` -> `destination`
- `scmle.data.store.processing.IncrementalProcessor.state_key` -> `state`
- `scmle.data.store.processing.Processing.duplicate_objects` -> `duplicates`
- `scmle.data.store.quality.Assessment.snapshot_id` -> `snapshot`
- `scmle.data.store.quality.Finding.row_level` -> `granular`
- `scmle.data.store.quality.MinRowsCheck` -> `Rows`
- `scmle.data.store.quality.NullFractionCheck` -> `Nulls`
- `scmle.data.store.quality.QualityGate` -> `Gate`
- `scmle.data.store.quality.QualityGateError` -> `GateError`
- `scmle.data.store.quality.RangeCheck` -> `Range`
- `scmle.data.store.quality.SchemaCheck` -> `Schema`
- `scmle.data.store.quality.UniqueKeyCheck` -> `Keys`
- `scmle.data.store.snapshot.DataContract` -> `Contract`
- `scmle.data.store.snapshot.ReadLog` -> `Log`
- `scmle.data.store.snapshot.SnapshotReader` -> `Reader`
- `scmle.data.store.snapshot.SnapshotRecord` -> `Record`
- `scmle.data.store.snapshot.SnapshotRecord.age_seconds` -> `age`
- `scmle.data.store.snapshot.SnapshotRecord.max_age_seconds` -> `staleness`
- `scmle.data.store.snapshot.SnapshotRecord.read_at` -> `read`
- `scmle.data.store.snapshot.SnapshotRecord.schema_matches` -> `conforms`
- `scmle.data.store.snapshot.SnapshotRecord.snapshot_id` -> `identifier`
- `scmle.data.store.snapshot.connector_reader` -> `adapt`
- `scmle.data.store.snapshot.parse_time` -> `parse`
- `scmle.data.store.snapshot.schema_digest` -> `fingerprint`
- `scmle.data.transformers.AsinhTarget` -> `Asinh`
- `scmle.data.transformers.SkewedLogTransformer` -> `Logarithm`
- `scmle.data.validation.columns.DatetimeKind` -> `Datetime`
- `scmle.data.validation.columns.Family.missingness_association` -> `discriminate`
- `scmle.data.validation.columns.TextKind` -> `Text`
- `scmle.data.validation.columns.outlier_rate` -> `rate`
- `scmle.data.validation.target.TaskResolver` -> `Resolver`
- `scmle.data.validation.target.TaskResolver.resolve_auto` -> `infer`
- `scmle.data.validation.target.check_events` -> `check`
- `scmle.evaluation.backtest.seasonal_naive` -> `repeat`
- `scmle.evaluation.bias_variance.Decomposition.bias_plus_noise` -> `confounded`
- `scmle.evaluation.bias_variance.Decomposition.variance_share` -> `share`
- `scmle.evaluation.bias_variance.noise_floor` -> `estimate`
- `scmle.evaluation.bootstrap.Uncertainty.minimum_resamples` -> `floor`
- `scmle.evaluation.bootstrap.Uncertainty.row_budget` -> `budget`
- `scmle.evaluation.comparison.Comparison.mean_difference` -> `difference`
- `scmle.evaluation.comparison.Comparison.probability_equivalent` -> `equivalent`
- `scmle.evaluation.comparison.Comparison.probability_first_better` -> `superior`
- `scmle.evaluation.comparison.Comparison.probability_second_better` -> `inferior`
- `scmle.evaluation.confidence.cv_interval` -> `bound`
- `scmle.evaluation.conformal.ConformalCalibrator.for_regression` -> `calibrate`
- `scmle.evaluation.conformal.ConformalCalibrator.weighted_interval` -> `reweight`
- `scmle.evaluation.coverage.coverage_report` -> `report`
- `scmle.evaluation.coverage.slice_coverage` -> `stratify`
- `scmle.evaluation.criteria.Criterion.higher_is_better` -> `direction`
- `scmle.evaluation.cv_plus.CvPlusEnsemble` -> `Ensemble`
- `scmle.evaluation.cv_plus.CvPlusEnsemble.fold_of_row` -> `folds`
- `scmle.evaluation.cv_plus.serialized_size` -> `measure`
- `scmle.evaluation.diagnostics.Calibration.applies_to` -> `tasks`
- `scmle.evaluation.diagnostics.DiagnosticInput` -> `Input`
- `scmle.evaluation.diagnostics.DiagnosticInput.feature_plan` -> `plan`
- `scmle.evaluation.diagnostics.DiagnosticInput.positive_label` -> `positive`
- `scmle.evaluation.diagnostics.DiagnosticInput.reference_features` -> `reference`
- `scmle.evaluation.diagnostics.DiagnosticInput.sensitive_columns` -> `sensitive`
- `scmle.evaluation.dirichlet.DirichletCalibrator` -> `Dirichlet`
- `scmle.evaluation.envelope.created_temporary` -> `require`
- `scmle.evaluation.fairness.Fairness.small_groups` -> `exclude`
- `scmle.evaluation.fit_health.Health.noise_share` -> `noise`
- `scmle.evaluation.forecast.ForecastMetric` -> `Metric`
- `scmle.evaluation.forecast.last_value` -> `persist`
- `scmle.evaluation.ipcw.Censoring.covariate_dependent` -> `dependent`
- `scmle.evaluation.ipcw.Censoring.n_floored` -> `floored`
- `scmle.evaluation.ipcw.Censoring.survival_of` -> `survival`
- `scmle.evaluation.longitudinal.declaration.Config.check_limits` -> `check`
- `scmle.evaluation.longitudinal.declaration.Config.confidence_level` -> `confidence`
- `scmle.evaluation.longitudinal.declaration.Config.max_iterations` -> `iterations`
- `scmle.evaluation.longitudinal.declaration.Config.propensity_clip` -> `clip`
- `scmle.evaluation.longitudinal.declaration.Config.reference_tolerance` -> `reference`
- `scmle.evaluation.longitudinal.declaration.Estimand.subject_identity` -> `subject`
- `scmle.evaluation.longitudinal.declaration.Estimand.time_column` -> `time`
- `scmle.evaluation.longitudinal.declaration.Estimand.treatment_column` -> `treatment`
- `scmle.evaluation.longitudinal.declaration.PeriodATE` -> `Period`
- `scmle.evaluation.longitudinal.declaration.PeriodATE.check_finite` -> `check`
- `scmle.evaluation.longitudinal.declaration.PeriodATE.control_rows` -> `control`
- `scmle.evaluation.longitudinal.declaration.PeriodATE.fraction_clipped` -> `clipped`
- `scmle.evaluation.longitudinal.declaration.PeriodATE.treated_rows` -> `treated`
- `scmle.evaluation.metrics.Repertoire.default_metric` -> `default`
- `scmle.evaluation.metrics.Repertoire.report_names` -> `reported`
- `scmle.evaluation.metrics.register_metric` -> `register`
- `scmle.evaluation.nested.Scores.inner_scores` -> `inner`
- `scmle.evaluation.nested.Scores.outer_scores` -> `outer`
- `scmle.evaluation.parameter_estimation.bayesian.fit_bayesian_linear` -> `update`
- `scmle.evaluation.parameter_estimation.causal.fit_propensity_estimator` -> `balance`
- `scmle.evaluation.parameter_estimation.config.Config.bootstrap_replicates` -> `replicates`
- `scmle.evaluation.parameter_estimation.config.Config.cluster_name` -> `cluster`
- `scmle.evaluation.parameter_estimation.config.Config.confidence_level` -> `confidence`
- `scmle.evaluation.parameter_estimation.config.Config.continuous_weight_cap` -> `cap`
- `scmle.evaluation.parameter_estimation.config.Config.cross_fitting_folds` -> `folds`
- `scmle.evaluation.parameter_estimation.config.Config.hierarchical_method` -> `hierarchy`
- `scmle.evaluation.parameter_estimation.config.Config.max_iterations` -> `iterations`
- `scmle.evaluation.parameter_estimation.config.Config.propensity_clip` -> `clip`
- `scmle.evaluation.parameter_estimation.config.Config.random_slope_position` -> `slope`
- `scmle.evaluation.parameter_estimation.config.Config.reference_tolerance` -> `reference`
- `scmle.evaluation.parameter_estimation.config.Config.reml_variance_bounds` -> `bounds`
- `scmle.evaluation.parameter_estimation.config.Config.treatment_position` -> `treatment`
- `scmle.evaluation.parameter_estimation.continuous.fit_continuous_estimator` -> `reweight`
- `scmle.evaluation.parameter_estimation.continuous.reference_continuous_ipw_effect` -> `recompute`
- `scmle.evaluation.parameter_estimation.crossfitting.fit_aipw_nuisance_models` -> `train`
- `scmle.evaluation.parameter_estimation.crossfitting.validate_cross_fitting_support` -> `overlap`
- `scmle.evaluation.parameter_estimation.declaration.BayesianPrior` -> `Prior`
- `scmle.evaluation.parameter_estimation.declaration.Estimand.feature_names` -> `features`
- `scmle.evaluation.parameter_estimation.declaration.ParameterEstimate` -> `Estimate`
- `scmle.evaluation.parameter_estimation.estimate.estimate_parameters` -> `infer`
- `scmle.evaluation.parameter_estimation.hierarchical.fit_hierarchical_estimator` -> `nest`
- `scmle.evaluation.parameter_estimation.hierarchical.hierarchical_reference` -> `recheck`
- `scmle.evaluation.parameter_estimation.inputs.raw_input_fingerprint` -> `imprint`
- `scmle.evaluation.parameter_estimation.inputs.validate_clusters` -> `validate`
- `scmle.evaluation.parameter_estimation.inputs.validate_matrix` -> `check`
- `scmle.evaluation.parameter_estimation.mixed.hierarchical_random_slope_diagnostics` -> `diagnose`
- `scmle.evaluation.parameter_estimation.mixed.hierarchical_random_slope_gls_system` -> `assemble`
- `scmle.evaluation.parameter_estimation.reml.fit_hierarchical_reml` -> `fit`
- `scmle.evaluation.parameter_estimation.reml.random_slope_covariance_from_reml_point` -> `decode`
- `scmle.evaluation.parameter_estimation.reml.random_slope_reml_profile_objective` -> `score`
- `scmle.evaluation.parameter_estimation.reml.validate_reml_optimizer_result` -> `vet`
- `scmle.evaluation.parameter_estimation.resampling.bootstrap_sample_digest` -> `digest`
- `scmle.evaluation.parameter_estimation.resampling.draw_causal_bootstrap_sample` -> `draw`
- `scmle.evaluation.parameter_estimation.rules.Rules.check_ranges` -> `check`
- `scmle.evaluation.parameter_estimation.sensitivity.sensitivity_report` -> `perturb`
- `scmle.evaluation.quantile.QuantileIntervals` -> `Intervals`
- `scmle.evaluation.quantile.QuantileIntervals.lower_model` -> `lower`
- `scmle.evaluation.quantile.QuantileIntervals.upper_model` -> `upper`
- `scmle.evaluation.ranking.RankingMetric` -> `Metric`
- `scmle.evaluation.reconcile.bottom_up` -> `aggregate`
- `scmle.evaluation.reconcile.coherence_residual` -> `measure`
- `scmle.evaluation.release.assessment.explanation_findings` -> `explain`
- `scmle.evaluation.release.finding.Tally.blocking_failures` -> `failures`
- `scmle.evaluation.release.finding.finite_real` -> `parse`
- `scmle.evaluation.release.verdict.Scorecard.blocking_failures` -> `failures`
- `scmle.evaluation.release.verdict.Scorecard.blocking_findings` -> `findings`
- `scmle.evaluation.release.verdict.Scorecard.counts_by_kind` -> `kinds`
- `scmle.evaluation.release.verdict.Scorecard.non_blocking_failures` -> `warnings`
- `scmle.evaluation.release.verdict.Scorecard.policy_schema_version` -> `policy`
- `scmle.evaluation.release.verdict.Verdict.blocking_reasons` -> `reasons`
- `scmle.evaluation.release.verdict.Verdict.policy_schema_version` -> `policy`
- `scmle.evaluation.replay.ClassifierPredictions` -> `Predictions`
- `scmle.evaluation.resources.Usage.model_mb` -> `size`
- `scmle.evaluation.resources.Usage.p95_latency_ms` -> `latency`
- `scmle.evaluation.resources.Usage.rows_timed` -> `timed`
- `scmle.evaluation.robustness.UnseenCategories` -> `Novelty`
- `scmle.evaluation.sequential.declaration.Config.check_limits` -> `check`
- `scmle.evaluation.sequential.declaration.Config.confidence_level` -> `confidence`
- `scmle.evaluation.sequential.declaration.Config.max_iterations` -> `iterations`
- `scmle.evaluation.sequential.declaration.Config.maximum_weight` -> `weight`
- `scmle.evaluation.sequential.declaration.Config.propensity_clip` -> `clip`
- `scmle.evaluation.sequential.declaration.Config.reference_tolerance` -> `reference`
- `scmle.evaluation.sequential.declaration.Estimand.subject_identity` -> `subject`
- `scmle.evaluation.sequential.declaration.Estimand.time_column` -> `time`
- `scmle.evaluation.sequential.declaration.Estimand.treatment_column` -> `treatment`
- `scmle.evaluation.sequential.report.PeriodDiagnostics` -> `Diagnostics`
- `scmle.evaluation.sequential.report.PeriodDiagnostics.check_finite` -> `check`
- `scmle.evaluation.sequential.report.PeriodDiagnostics.control_rows` -> `control`
- `scmle.evaluation.sequential.report.PeriodDiagnostics.effective_sample_size` -> `ess`
- `scmle.evaluation.sequential.report.PeriodDiagnostics.fraction_weight_truncated` -> `truncated`
- `scmle.evaluation.sequential.report.PeriodDiagnostics.maximum_untruncated_weight` -> `untruncated`
- `scmle.evaluation.sequential.report.PeriodDiagnostics.maximum_weight` -> `weight`
- `scmle.evaluation.sequential.report.PeriodDiagnostics.treated_rows` -> `treated`
- `scmle.evaluation.sequential.report.RegimeEstimate` -> `Estimate`
- `scmle.evaluation.sequential.report.RegimeEstimate.effective_sample_size` -> `ess`
- `scmle.evaluation.sequential.report.RegimeEstimate.weight_sum` -> `weights`
- `scmle.evaluation.shift_weights.Ratios.effective_size` -> `effective`
- `scmle.evaluation.shift_weights.StoredShiftWeights` -> `Weights`
- `scmle.evaluation.shift_weights.StoredShiftWeights.test_weights` -> `test`
- `scmle.evaluation.task_gate.tier_ceiling` -> `cap`
- `scmle.evaluation.uplift.Propensity.treated_share` -> `treated`
- `scmle.evaluation.uplift.average_effect` -> `average`
- `scmle.inference.evidence.Link.event_id` -> `event`
- `scmle.inference.evidence.Linker.write_atomically` -> `write`
- `scmle.inference.guard.Admission.max_concurrent` -> `capacity`
- `scmle.inference.guard.Admission.timeout_seconds` -> `timeout`
- `scmle.inference.mapping.Mapper.case_insensitive` -> `insensitive`
- `scmle.inference.mapping.Mapper.strip_whitespace` -> `whitespace`
- `scmle.inference.onnx_export.load_converter` -> `load`
- `scmle.models.boosting.boosters.Booster.classifier_name` -> `classifier`
- `scmle.models.boosting.boosters.Booster.fit_param_names` -> `fitting`
- `scmle.models.boosting.boosters.Booster.fixed_params` -> `fixed`
- `scmle.models.boosting.boosters.Booster.flatten_predictions` -> `predictions`
- `scmle.models.boosting.boosters.Booster.needs_integer_labels` -> `relabel`
- `scmle.models.boosting.boosters.Booster.regressor_name` -> `regressor`
- `scmle.models.boosting.boosters.Booster.stopping_rounds` -> `rounds`
- `scmle.models.boosting.boosters.LightGbm` -> `Lightgbm`
- `scmle.models.custom.Registration.handles_missing` -> `missing`
- `scmle.models.custom.Registration.needs_scaling` -> `scaling`
- `scmle.models.custom.Registration.search_space` -> `space`
- `scmle.models.custom.Registration.sparse_input` -> `sparse`
- `scmle.models.custom.register_estimator` -> `register`
- `scmle.models.custom.unregister_estimator` -> `unregister`
- `scmle.models.deeplearning.contracts.Boundary.model_family` -> `family`
- `scmle.models.deeplearning.contracts.Boundary.required_extras` -> `extras`
- `scmle.models.deeplearning.contracts.Checkpoint.atomic_replace` -> `replace`
- `scmle.models.deeplearning.contracts.Checkpoint.trusted_local_storage` -> `trusted`
- `scmle.models.deeplearning.contracts.Contract.input_dtype` -> `dtype`
- `scmle.models.deeplearning.contracts.Contract.input_rank` -> `rank`
- `scmle.models.deeplearning.contracts.Contribution.feature_count` -> `features`
- `scmle.models.deeplearning.engines.descent.Descent.train_epoch` -> `train`
- `scmle.models.deeplearning.engines.network.Network.weighted_loss` -> `weigh`
- `scmle.models.deeplearning.engines.network.Plan.batch_rows` -> `rows`
- `scmle.models.deeplearning.engines.network.Plan.second_order` -> `order`
- `scmle.models.deeplearning.engines.network.Plan.total_steps` -> `steps`
- `scmle.models.deeplearning.engines.network.Plan.updates_per_epoch` -> `updates`
- `scmle.models.deeplearning.engines.network.Plan.warmup_steps` -> `warmup`
- `scmle.models.deeplearning.engines.trainer.Trainer.raw_outputs` -> `emit`
- `scmle.models.deeplearning.engines.trainer.Trainer.validation_score` -> `evaluate`
- `scmle.models.deeplearning.estimators.KerasClassifier.engine_path` -> `engine`
- `scmle.models.deeplearning.estimators.TabPfn` -> `Tabpfn`
- `scmle.models.deeplearning.estimators.TabPfn.engine_path` -> `engine`
- `scmle.models.deeplearning.foundation.Classifier.class_name` -> `estimator`
- `scmle.models.deeplearning.jepa_engine.Settings.ema_decay` -> `decay`
- `scmle.models.deeplearning.jepa_engine.Settings.embedding_size` -> `embedding`
- `scmle.models.deeplearning.jepa_engine.Settings.hidden_size` -> `hidden`
- `scmle.models.deeplearning.jepa_engine.Settings.mask_probability` -> `probability`
- `scmle.models.deeplearning.jepa_engine.Settings.variance_weight` -> `weight`
- `scmle.models.deeplearning.jepa_engine.Trainer.train_epoch` -> `train`
- `scmle.models.deeplearning.keras_engine.Trainer.raw_outputs` -> `emit`
- `scmle.models.deeplearning.networks.Jepa.family_contract` -> `contract`
- `scmle.models.deeplearning.networks.KerasMlp` -> `Keras`
- `scmle.models.deeplearning.networks.TabPfn` -> `Tabpfn`
- `scmle.models.documents.archive.file_digest` -> `digest`
- `scmle.models.documents.estimator.Estimator.curation_report` -> `report`
- `scmle.models.documents.estimator.Estimator.model_digest` -> `digest`
- `scmle.models.documents.records.Drift.duplicate_rate` -> `duplicates`
- `scmle.models.documents.records.Drift.language_distance` -> `language`
- `scmle.models.documents.records.Drift.mean_character_delta` -> `characters`
- `scmle.models.documents.records.Evaluation.sample_count` -> `samples`
- `scmle.models.documents.records.Explanation.model_digest` -> `digest`
- `scmle.models.images.archive.file_digest` -> `digest`
- `scmle.models.images.estimator.Estimator.curation_report` -> `report`
- `scmle.models.images.estimator.Estimator.feature_names` -> `names`
- `scmle.models.images.estimator.Estimator.make_feature_names` -> `label`
- `scmle.models.images.estimator.Estimator.model_digest` -> `digest`
- `scmle.models.images.records.Config.target_size` -> `size`
- `scmle.models.images.records.Drift.duplicate_rate` -> `duplicates`
- `scmle.models.images.records.Drift.mean_pixel_distance` -> `pixels`
- `scmle.models.images.records.Evaluation.sample_count` -> `samples`
- `scmle.models.images.records.Explanation.model_digest` -> `digest`
- `scmle.models.multitarget.adapters.MultioutputRidge` -> `Ridge`
- `scmle.models.multitarget.estimators.PerTarget` -> `Panel`
- `scmle.models.ordinal.estimators.CumulativeThresholdRegressor` -> `Threshold`
- `scmle.models.ranking.estimators.ConstantRanker` -> `Constant`
- `scmle.models.ranking.estimators.LibraryRanker` -> `Library`
- `scmle.models.ranking.estimators.PointwiseRanker` -> `Scorer`
- `scmle.models.registry.Catalog.load_plugins` -> `load`
- `scmle.models.registry.Catalog.plugin_failures` -> `failures`
- `scmle.models.registry.builtin_names` -> `inventory`
- `scmle.models.sklearn.bagging.BaggedKnn` -> `Neighbours`
- `scmle.models.sklearn.bagging.BaggedLogistic` -> `Logit`
- `scmle.models.sklearn.classical.HistGradientBoosting` -> `Histogram`
- `scmle.models.sklearn.classical.Learner.fixed_params` -> `fixed`
- `scmle.models.survival.estimators.DiscreteTimeBoosting` -> `Boosting`
- `scmle.models.survival.estimators.SurvivalEstimator` -> `Survival`
- `scmle.models.thresholds.BalancedAccuracyObjective` -> `Balance`
- `scmle.models.thresholds.Costs.false_negative_cost` -> `miss`
- `scmle.models.thresholds.Costs.false_positive_cost` -> `alarm`
- `scmle.models.uplift.estimators.CrossLearner` -> `Cross`
- `scmle.models.uplift.estimators.SingleModelLearner` -> `Pool`
- `scmle.models.uplift.estimators.TLearner` -> `Pair`
- `scmle.serving.modality.ModalityHttpServing.artifact_digest` -> `digest`
- `scmle.serving.modality.ModalityHttpServing.max_request_bytes` -> `payload`
- `scmle.serving.modality.ModalityHttpServing.max_samples` -> `batch`
- `scmle.serving.modality.ModalityHttpServing.require_lifecycle_report` -> `audited`
- `scmle.serving.modality.ModalitySampleDecoder` -> `Decoder`
- `scmle.serving.server.batch.Batcher.score_file` -> `score`
- `scmle.serving.server.contract.Server.artifact_digest` -> `digest`
- `scmle.serving.server.contract.Server.on_null` -> `missing`
- `scmle.serving.server.contract.Server.on_unseen` -> `unseen`
- `scmle.serving.server.contract.Server.schema_digest` -> `layout`
- `scmle.serving.server.contract.Server.warmup_records` -> `records`
- `scmle.serving.server.handler.Exchange.request_id` -> `identifier`
- `scmle.serving.server.web.HttpServing` -> `Service`
- `scmle.serving.server.web.HttpServing.drain_seconds` -> `drain`
- `scmle.serving.server.web.HttpServing.max_records` -> `batch`
- `scmle.serving.server.web.HttpServing.max_request_bytes` -> `payload`
- `scmle.serving.server.web.HttpServing.request_timeout_seconds` -> `timeout`
- `scmle.monitoring.abtest.compare_arms` -> `compare`
- `scmle.monitoring.alerts.Alert.alert_id` -> `identifier`
- `scmle.monitoring.alerts.Alert.created_at` -> `created`
- `scmle.monitoring.alerts.Alert.evidence_digest` -> `digest`
- `scmle.monitoring.alerts.Alert.from_evidence` -> `assemble`
- `scmle.monitoring.alerts.Delivery.alert_id` -> `alert`
- `scmle.monitoring.alerts.Delivery.observed_at` -> `observed`
- `scmle.monitoring.alerts.Pager.backoff_seconds` -> `backoff`
- `scmle.monitoring.alerts.Pager.max_attempts` -> `attempts`
- `scmle.monitoring.alerts.Pager.timeout_seconds` -> `timeout`
- `scmle.monitoring.champion.Comparison.challenger_score` -> `challenger`
- `scmle.monitoring.champion.Comparison.champion_score` -> `champion`
- `scmle.monitoring.champion.Comparison.probability_better` -> `better`
- `scmle.monitoring.events.PredictionLog` -> `Journal`
- `scmle.monitoring.events.PredictionLog.log_observability` -> `log`
- `scmle.monitoring.events.PredictionLog.observability_path` -> `sidecar`
- `scmle.monitoring.events.PredictionLog.observability_policy` -> `policy`
- `scmle.monitoring.events.PredictionLog.record_outcomes` -> `record`
- `scmle.monitoring.events.PredictionLog.run_id` -> `run`
- `scmle.monitoring.incidents.Incidents.read_events` -> `read`
- `scmle.monitoring.incidents.incident_id` -> `identify`
- `scmle.monitoring.incidents.require_text` -> `require`
- `scmle.monitoring.monitor.Drift.high_share` -> `share`
- `scmle.monitoring.monitor.FeatureDriftAdvisor` -> `Inputs`
- `scmle.monitoring.monitor.OutputDriftAdvisor` -> `Outputs`
- `scmle.monitoring.observability.Evaluation.expired_metrics` -> `metrics`
- `scmle.monitoring.observability.Evaluation.future_metrics` -> `future`
- `scmle.monitoring.observability.Evaluation.missing_signals` -> `signals`
- `scmle.monitoring.observability.Evaluation.observed_at` -> `observed`
- `scmle.monitoring.observability.Evaluation.threshold_breaches` -> `breaches`
- `scmle.monitoring.observability.parse_timestamp` -> `parse`
- `scmle.monitoring.sequential_tests.Betting.log_capital` -> `capital`
- `scmle.monitoring.sequential_tests.Betting.null_mean` -> `null`
- `scmle.monitoring.sequential_tests.Confidence.lower_tests` -> `lower`
- `scmle.monitoring.sequential_tests.Confidence.upper_tests` -> `upper`
- `scmle.monitoring.sequential_tests.Mixture.log_capital` -> `capital`
- `scmle.monitoring.sequential_tests.Mixture.log_weights` -> `weights`
- `scmle.monitoring.sequential_tests.Mixture.null_mean` -> `null`
- `scmle.monitoring.sequential_tests.PromotionSequence` -> `Sequence`
- `scmle.monitoring.sequential_tests.validate_unit` -> `validate`
- `scmle.monitoring.shadow.Agreement.disagreement_rate` -> `disagreement`
- `scmle.monitoring.shadow.Agreement.mean_probability_gap` -> `gap`
- `scmle.monitoring.shadow.Understudy.challenger_output` -> `output`
- `scmle.monitoring.shadow.Understudy.champion_output` -> `incumbent`
- `scmle.monitoring.slo.Assessment.error_budget_remaining` -> `remaining`
- `scmle.monitoring.slo.Assessment.in_window_count` -> `windowed`
- `scmle.monitoring.slo.Assessment.incident_required` -> `required`
- `scmle.monitoring.slo.Assessment.observed_at` -> `observed`
- `scmle.monitoring.slo.Assessment.observed_maximum` -> `maximum`
- `scmle.monitoring.slo.Assessment.sample_count` -> `samples`
- `scmle.monitoring.slo.Slo.alert_route` -> `route`
- `scmle.monitoring.slo.Slo.metric_name` -> `metric`
- `scmle.monitoring.slo.Slo.minimum_samples` -> `samples`
- `scmle.monitoring.slo.Slo.window_days` -> `window`
- `scmle.monitoring.slo.parse_timestamp` -> `parse`
- `scmle.monitoring.slo.require_text` -> `require`
- `scmle.operations.continuous.evaluation.ContinuousEvaluation` -> `Evaluation`
- `scmle.operations.continuous.evaluation.ContinuousEvaluation.last_proposal_batch` -> `proposed`
- `scmle.operations.continuous.evaluation.ContinuousEvaluation.seen_alarms` -> `alarms`
- `scmle.operations.continuous.feeding.Feeding.record_training` -> `record`
- `scmle.operations.continuous.feeding.Feeding.seen_alarms` -> `alarms`
- `scmle.operations.continuous.policies.RetrainDecision` -> `Decision`
- `scmle.operations.continuous.policies.RetrainDecision.alarm_gates_retrain` -> `retrain`
- `scmle.operations.continuous.policies.RetrainDecision.escalation_id` -> `escalation`
- `scmle.operations.continuous.policies.RetrainDecision.held_back` -> `withheld`
- `scmle.operations.continuous.policies.RetrainPolicy` -> `Policy`
- `scmle.operations.continuous.promotion.holdback_check` -> `check`
- `scmle.operations.continuous.promotion.post_promotion_check` -> `reassess`
- `scmle.operations.continuous.records.TrainingHistory` -> `History`
- `scmle.operations.continuous.records.dataset_version` -> `stamp`
- `scmle.operations.continuous.records.load_dataset` -> `load`
- `scmle.operations.continuous.retraining.Retraining.run_approved_retrain` -> `execute`
- `scmle.operations.controller.Controller.dead_man` -> `escalate`
- `scmle.operations.controller.Intake.run_batch` -> `batch`
- `scmle.operations.controller.Intake.run_labels` -> `label`
- `scmle.operations.controller.Limits.max_idle_ticks` -> `idle`
- `scmle.operations.controller.Limits.max_unlabelled_ticks` -> `unlabelled`
- `scmle.operations.controller.file_digest` -> `checksum`
- `scmle.operations.lifecycle.Ledger.skip_reason` -> `skip`
- `scmle.operations.lifecycle.Maintainer.rollout_decides` -> `decides`
- `scmle.operations.lifecycle.Maintainer.work_dir` -> `workspace`
- `scmle.operations.lifecycle.Rollback.rollout_decides` -> `decides`
- `scmle.operations.lifecycle.Staging.rollout_decides` -> `decides`
- `scmle.operations.lifecycle.Staging.work_dir` -> `workspace`
- `scmle.operations.logs.Journal.artifact_digest` -> `digest`
- `scmle.operations.logs.Journal.model_version` -> `version`
- `scmle.operations.metrics.Instrumentation.artifact_digest` -> `digest`
- `scmle.operations.metrics.Instrumentation.model_version` -> `version`
- `scmle.operations.notify.Delivery.http_status` -> `code`
- `scmle.operations.notify.Delivery.idempotency_key` -> `idempotency`
- `scmle.operations.notify.WebhookSender` -> `Sender`
- `scmle.operations.notify.WebhookSender.backoff_seconds` -> `backoff`
- `scmle.operations.notify.WebhookSender.max_attempts` -> `attempts`
- `scmle.operations.notify.verify_signature` -> `verify`
- `scmle.operations.recovery.Measurement.rpo_lost` -> `lost`
- `scmle.operations.recovery.Measurement.rto_seconds` -> `rto`
- `scmle.operations.recovery.Outcome.fault_id` -> `fault`
- `scmle.operations.recovery.Runner.not_run` -> `skip`
- `scmle.operations.recovery.time_scale` -> `scale`
- `scmle.operations.respond.Desk.artifact_digest` -> `digest`
- `scmle.operations.respond.Desk.model_version` -> `version`
- `scmle.operations.respond.Response.audit_head` -> `head`
- `scmle.operations.respond.Response.incident_id` -> `incident`
- `scmle.operations.respond.Response.telemetry_digest` -> `digest`
- `scmle.operations.rollout_hook.Hook.champion_id` -> `champion`
- `scmle.operations.rollout_hook.Hook.experiment_id` -> `study`
- `scmle.operations.signals.SignalMonitor` -> `Monitor`
- `scmle.operations.signals.SignalMonitor.observe_outcomes` -> `observe`
- `scmle.operations.signals.SignalThresholds` -> `Thresholds`
- `scmle.operations.signals.SignalThresholds.invalid_request_rate` -> `invalid`
- `scmle.operations.signals.SignalThresholds.latency_p95_seconds` -> `latency`
- `scmle.operations.signals.SignalThresholds.loss_tolerance` -> `tolerance`
- `scmle.operations.signals.SignalThresholds.missing_rate_increase` -> `missingness`
- `scmle.operations.signals.SignalThresholds.reference_loss` -> `loss`
- `scmle.operations.signals.SignalThresholds.server_error_rate` -> `errors`
- `scmle.operations.signals.Window.min_samples` -> `minimum`
- `scmle.operations.signals.Window.sample_rate` -> `sampling`
- `scmle.operations.signals.Window.window_seconds` -> `window`
- `scmle.operations.signals.as_metric_samples` -> `convert`
- `scmle.operations.spool.MetricsSpool` -> `Spool`
- `scmle.pipeline.engine.Board.check_cancelled` -> `check`
- `scmle.pipeline.engine.Holder.check_cancelled` -> `check`
- `scmle.pipeline.fingerprint.ml_difficulty` -> `gauge`
- `scmle.pipeline.ingest_stage.read_frame` -> `read`
- `scmle.pipeline.ingest_stage.resolve_entities` -> `resolve`
- `scmle.pipeline.inspection.Inspection.check_weights` -> `check`
- `scmle.pipeline.inspection.Inspection.duplicate_count` -> `count`
- `scmle.pipeline.journal.Journal.trial_counter` -> `counter`
- `scmle.pipeline.journal.Journal.write_json` -> `write`
- `scmle.pipeline.modality_lifecycle.checkpoints.Checkpoint.read_verified` -> `load`
- `scmle.pipeline.modality_lifecycle.checkpoints.Checkpoint.verify_signature` -> `verify`
- `scmle.pipeline.modality_lifecycle.containers.LifecycleCancelledError` -> `AbortedError`
- `scmle.pipeline.modality_lifecycle.curators.Curation.read_verified` -> `load`
- `scmle.pipeline.modality_lifecycle.curators.Curation.verify_signature` -> `verify`
- `scmle.pipeline.modality_lifecycle.curators.ExtensionCurator` -> `Extension`
- `scmle.pipeline.modality_lifecycle.curators.ExtensionCurator.curation_callback` -> `callback`
- `scmle.pipeline.modality_lifecycle.curators.ExtensionCurator.dataset_hash_value` -> `identity`
- `scmle.pipeline.modality_lifecycle.curators.ExtensionCurator.sample_values` -> `records`
- `scmle.pipeline.modality_lifecycle.curators.Preparer.explanation_ground_truth` -> `corroborate`
- `scmle.pipeline.modality_lifecycle.curators.Preparer.sample_id` -> `sample`
- `scmle.pipeline.modality_lifecycle.explanation.ModelExplainabilityStage` -> `Explainability`
- `scmle.pipeline.modality_lifecycle.explanation.Stability.perturbation_reports` -> `perturbed`
- `scmle.pipeline.modality_lifecycle.explanation.Stability.perturbation_stability` -> `stability`
- `scmle.pipeline.modality_lifecycle.explanation.Stability.zero_ablation_consistency` -> `consistency`
- `scmle.pipeline.modality_lifecycle.plans.Plan.cancellation_check` -> `check`
- `scmle.pipeline.modality_lifecycle.plans.Plan.checkpoint_target` -> `target`
- `scmle.pipeline.modality_lifecycle.plans.Plan.package_preexisting` -> `preexisting`
- `scmle.pipeline.modality_lifecycle.plans.Plan.require_independent_ground_truth` -> `independent`
- `scmle.pipeline.modality_lifecycle.plans.Plan.signing_key` -> `key`
- `scmle.pipeline.modality_lifecycle.predictors.Predictor.feature_names` -> `names`
- `scmle.pipeline.modality_lifecycle.predictors.Predictor.features_for` -> `featurize`
- `scmle.pipeline.modality_lifecycle.predictors.Predictor.from_package` -> `load`
- `scmle.pipeline.modality_lifecycle.predictors.Predictor.lifecycle_report_digest` -> `report`
- `scmle.pipeline.modality_lifecycle.predictors.Predictor.training_dataset_hash` -> `dataset`
- `scmle.pipeline.modality_lifecycle.preparers.audio.AudioPreparer` -> `Audio`
- `scmle.pipeline.modality_lifecycle.preparers.audio.AudioPreparer.background_noise_robustness` -> `perturb`
- `scmle.pipeline.modality_lifecycle.preparers.document.DocumentPreparer` -> `Document`
- `scmle.pipeline.modality_lifecycle.preparers.geospatial.GeospatialPreparer` -> `Geospatial`
- `scmle.pipeline.modality_lifecycle.preparers.graph.GraphPreparer` -> `Graph`
- `scmle.pipeline.modality_lifecycle.preparers.image.ImagePreparer` -> `Image`
- `scmle.pipeline.modality_lifecycle.preparers.raster.Imagery.decoder_name` -> `codec`
- `scmle.pipeline.modality_lifecycle.preparers.raster.Imagery.labels_by_source` -> `annotations`
- `scmle.pipeline.modality_lifecycle.preparers.raster.Imagery.max_pixels` -> `pixels`
- `scmle.pipeline.modality_lifecycle.preparers.video.Footage.frame_decoder` -> `decoder`
- `scmle.pipeline.modality_lifecycle.preparers.video.Footage.max_frame_pixels` -> `pixels`
- `scmle.pipeline.modality_lifecycle.preparers.video.Footage.max_frames` -> `frames`
- `scmle.pipeline.modality_lifecycle.preparers.video.Footage.temporal_cutoff` -> `cutoff`
- `scmle.pipeline.modality_lifecycle.reporting.Record.read_verified` -> `load`
- `scmle.pipeline.modality_lifecycle.reporting.Record.verify_signature` -> `verify`
- `scmle.pipeline.modality_lifecycle.state.Board.check_cancelled` -> `check`
- `scmle.pipeline.modality_lifecycle.state.Stage.performance_operation` -> `operation`
- `scmle.pipeline.modality_lifecycle.verification.file_digest` -> `digest`
- `scmle.pipeline.modality_lifecycle.verification.load_package` -> `load`
- `scmle.pipeline.modality_lifecycle.verification.require_feature_names` -> `validate`
- `scmle.pipeline.modality_lifecycle.verification.verify_package_manifest` -> `inspect`
- `scmle.pipeline.orchestrator.Orchestrator.cancel_event` -> `event`
- `scmle.pipeline.orchestrator.Orchestrator.capability_registry` -> `capabilities`
- `scmle.pipeline.orchestrator.Orchestrator.consult_checkpoints` -> `consult`
- `scmle.pipeline.orchestrator.Orchestrator.tracking_path` -> `tracking`
- `scmle.pipeline.orchestrator.environment_lock` -> `lock`
- `scmle.pipeline.planner.GpuFilter` -> `Gpu`
- `scmle.pipeline.planner.MonotonicFilter` -> `Monotonicity`
- `scmle.pipeline.profiler.Profiler.monotonic_features` -> `constrain`
- `scmle.pipeline.roster.extension_capability` -> `describe`
- `scmle.pipeline.rules.Situation.approved_models` -> `models`
- `scmle.pipeline.services.Services.approved_plan` -> `plan`
- `scmle.pipeline.services.Services.cancel_event` -> `event`
- `scmle.pipeline.services.Services.capability_observation` -> `observation`
- `scmle.pipeline.services.Services.capability_registry` -> `capabilities`
- `scmle.pipeline.services.Services.input_frame` -> `frame`
- `scmle.pipeline.stages.admission.Admission.baseline_runner` -> `freeze`
- `scmle.pipeline.stages.admission.Admission.qualify_exploration` -> `qualify`
- `scmle.pipeline.stages.assessment.Exam.final_pipeline` -> `pipeline`
- `scmle.pipeline.stages.assessment.Exam.test_rows` -> `rows`
- `scmle.pipeline.stages.assessment.FinalEvaluationStage` -> `Assessment`
- `scmle.pipeline.stages.defaults.default_stages` -> `sequence`
- `scmle.pipeline.stages.diagnosis.Diagnosis.bias_variance` -> `decompose`
- `scmle.pipeline.stages.diagnosis.Diagnosis.forecast_backtest` -> `forecast`
- `scmle.pipeline.stages.diagnosis.Diagnosis.learning_curve` -> `chart`
- `scmle.pipeline.stages.diagnosis.Diagnosis.nested_validation` -> `revalidate`
- `scmle.pipeline.stages.documentation.Documentation.explanation_evidence` -> `explain`
- `scmle.pipeline.stages.examination.Examination.uplift_report` -> `report`
- `scmle.pipeline.stages.exploration.Escrow.holds_for_coverage` -> `sealed`
- `scmle.pipeline.stages.impounding.Impounding.check_known_entity` -> `recognize`
- `scmle.pipeline.stages.ingestion.IngestStage` -> `Ingest`
- `scmle.pipeline.stages.ingestion.Intake.cleaning_notes` -> `notes`
- `scmle.pipeline.stages.ingestion.Intake.read_seconds` -> `read`
- `scmle.pipeline.stages.labelling.Labelling.set_aside_unlabeled` -> `sideline`
- `scmle.pipeline.stages.packaging.Package.evidence_graph` -> `graph`
- `scmle.pipeline.stages.packaging.PackageStage` -> `Packaging`
- `scmle.pipeline.stages.planning.Blueprint.capability_registry` -> `registry`
- `scmle.pipeline.stages.profiling.ProfileStage` -> `Profiling`
- `scmle.pipeline.stages.qualification.Qualification.assess_robustness` -> `assess`
- `scmle.pipeline.stages.releasing.Releasing.evidence_index` -> `index`
- `scmle.pipeline.stages.releasing.Releasing.release_evaluation` -> `release`
- `scmle.pipeline.stages.scoring.choose_decision_threshold` -> `choose`
- `scmle.pipeline.stages.scoring.reference_scores` -> `anchor`
- `scmle.pipeline.stages.selecting.Choice.pareto_front` -> `front`
- `scmle.pipeline.stages.selecting.Choice.pending_ledger` -> `ledger`
- `scmle.pipeline.stages.selecting.SelectStage` -> `Selection`
- `scmle.pipeline.stages.selecting.SelectStage.select_on_front` -> `balance`
- `scmle.pipeline.stages.training.Search.trial_counter` -> `counter`
- `scmle.pipeline.stages.training.TrainStage` -> `Training`
- `scmle.pipeline.suite.run_suite` -> `run`
- `scmle.pipeline.trials.Job.fold_count` -> `folds`
- `scmle.pipeline.trials.Job.model_name` -> `model`
- `scmle.pipeline.trials.Job.trial_id` -> `trial`
- `scmle.pipeline.trials.Payload.ceiling_seconds` -> `ceiling`
- `scmle.pipeline.trials.Payload.feature_plan` -> `plan`
- `scmle.pipeline.trials.Payload.memory_gb` -> `memory`
- `scmle.pipeline.trials.Payload.positive_label` -> `positive`
- `scmle.pipeline.trials.Runner.feature_plan` -> `plan`
- `scmle.pipeline.trials.Runner.run_many` -> `dispatch`
- `scmle.pipeline.trials.evaluate_payload` -> `evaluate`
- `scmle.pipeline.tuning.Tuner.run_batch` -> `batch`
- `scmle.runtime.limits.Governor.skip_reason` -> `skip`
- `scmle.runtime.limits.Governor.started_at` -> `started`
- `scmle.runtime.limits.Supervisor.ceiling_seconds` -> `ceiling`
- `scmle.runtime.limits.Supervisor.memory_gb` -> `memory`
- `scmle.runtime.limits.peak_memory_gb` -> `watermark`
- `scmle.runtime.randomness.component_rng` -> `spawn`
- `scmle.runtime.randomness.component_seed_sequence` -> `sequence`
- `scmle.runtime.randomness.derive_int_seed` -> `narrow`
- `scmle.runtime.randomness.seed_path` -> `seed`
- `scmle.runtime.resource_observation.Observation.captured_at` -> `captured`
- `scmle.runtime.resource_observation.Observation.disk_path` -> `disk`
- `scmle.runtime.resource_observation.Observation.extra_observations` -> `observations`
- `scmle.runtime.resource_observation.observe_runtime_resources` -> `observe`
- `scmle.runtime.resource_observation.project_extra_requirements` -> `inventory`
- `scmle.runtime.retry.Retries.max_attempts` -> `attempts`
- `scmle.runtime.state.Tracker.config_hash` -> `config`
- `scmle.runtime.state.Tracker.run_id` -> `run`
- `scmle.workflow.definition.CatchUp` -> `Backfill`
- `scmle.workflow.definition.Step.concurrency_group` -> `concurrency`
- `scmle.workflow.definition.Step.cost_budget` -> `budget`
- `scmle.workflow.definition.Step.depends_on` -> `needs`
- `scmle.workflow.definition.Step.expires_seconds` -> `expiry`
- `scmle.workflow.definition.Step.timeout_seconds` -> `timeout`
- `scmle.workflow.definition.StepKind` -> `Kind`
- `scmle.workflow.definition.Workflow.cost_budget` -> `budget`
- `scmle.workflow.definition.Workflow.group_limits` -> `limits`
- `scmle.workflow.definition.Workflow.max_concurrent_runs` -> `concurrency`
- `scmle.workflow.definition.Workflow.max_parallel` -> `parallel`
- `scmle.workflow.definition.standard_workflow` -> `scaffold`
- `scmle.workflow.executor.context.StepContext` -> `Context`
- `scmle.workflow.executor.context.StepContext.idempotency_key` -> `key`
- `scmle.workflow.executor.context.StepContext.run_budget` -> `budget`
- `scmle.workflow.executor.context.StepContext.run_id` -> `run`
- `scmle.workflow.executor.context.StepContext.run_spent` -> `accrued`
- `scmle.workflow.executor.failures.ConcurrencyLimitError` -> `CapacityError`
- `scmle.workflow.executor.failures.StepBudgetError` -> `BudgetError`
- `scmle.workflow.executor.leases.Leases.renew_lease` -> `renew`
- `scmle.workflow.executor.records.Records.approver_keys` -> `approvers`
- `scmle.workflow.executor.records.Records.lease_seconds` -> `tenure`
- `scmle.workflow.executor.records.Records.run_record` -> `record`
- `scmle.workflow.executor.records.Records.step_record` -> `step`
- `scmle.workflow.executor.records.run_id_for` -> `identify`
- `scmle.workflow.executor.steps.Steps.idempotency_key` -> `key`
- `scmle.workflow.executor.steps.Steps.run_step` -> `process`
- `scmle.api.curator.Curator.output_dir` -> `directory`
- `scmle.api.curator.Curator.signing_key` -> `key`
- `scmle.api.non_tabular.Modeler.checkpoint_path` -> `checkpoint`
- `scmle.api.non_tabular.Modeler.observed_adapter` -> `observed`
- `scmle.api.non_tabular.Modeler.output_dir` -> `directory`
- `scmle.api.non_tabular.Modeler.performance_baseline` -> `baseline`
- `scmle.api.non_tabular.Modeler.performance_budget` -> `budget`
- `scmle.api.non_tabular.Modeler.require_independent_ground_truth` -> `independent`
- `scmle.api.non_tabular.Modeler.signing_key` -> `key`
- `scmle.api.non_tabular.Scope.decoder_policy` -> `policy`
- `scmle.api.non_tabular.Scope.model_family` -> `family`
- `scmle.api.non_tabular.UnsupportedNonTabularModelError` -> `UnsupportedError`
- `scmle.api.non_tabular.video_scope` -> `qualify`
- `scmle.api.predict.load_model` -> `load`
- `scmle.api.project.Definition.baseline_column` -> `baseline`
- `scmle.api.project.Definition.baseline_subject` -> `subject`
- `scmle.api.project.Definition.cluster_address` -> `address`
- `scmle.api.project.Definition.embargo_rows` -> `rows`
- `scmle.api.project.Definition.embedding_model` -> `model`
- `scmle.api.project.Definition.estimation_policy` -> `policy`
- `scmle.api.project.Definition.event_column` -> `event`
- `scmle.api.project.Definition.excluded_columns` -> `excluded`
- `scmle.api.project.Definition.feature_delays` -> `delays`
- `scmle.api.project.Definition.feature_graph` -> `graph`
- `scmle.api.project.Definition.forecast_calendar` -> `calendar`
- `scmle.api.project.Definition.forecast_lags` -> `lags`
- `scmle.api.project.Definition.forecast_windows` -> `windows`
- `scmle.api.project.Definition.framing_draft` -> `draft`
- `scmle.api.project.Definition.group_column` -> `group`
- `scmle.api.project.Definition.horizon_rows` -> `span`
- `scmle.api.project.Definition.id_columns` -> `identifiers`
- `scmle.api.project.Definition.ingest_plan` -> `ingest`
- `scmle.api.project.Definition.leakage_attestations` -> `attestations`
- `scmle.api.project.Definition.leakage_policy` -> `leakage`
- `scmle.api.project.Definition.logged_action_column` -> `action`
- `scmle.api.project.Definition.monotonic_constraints` -> `constraints`
- `scmle.api.project.Definition.ordinal_order` -> `order`
- `scmle.api.project.Definition.output_dir` -> `directory`
- `scmle.api.project.Definition.propensity_column` -> `propensity`
- `scmle.api.project.Definition.pseudo_label_confidence` -> `confidence`
- `scmle.api.project.Definition.query_column` -> `query`
- `scmle.api.project.Definition.seasonal_period` -> `period`
- `scmle.api.project.Definition.sensitive_columns` -> `sensitive`
- `scmle.api.project.Definition.test_fraction` -> `holdout`
- `scmle.api.project.Definition.text_encoding` -> `encoding`
- `scmle.api.project.Definition.time_budget` -> `budget`
- `scmle.api.project.Definition.time_column` -> `timestamp`
- `scmle.api.project.Definition.treatment_column` -> `treatment`
- `scmle.api.project.Definition.unavailable_at_prediction` -> `unavailable`
- `scmle.api.project.Definition.weight_column` -> `weight`
- `scmle.api.project.Definition.window_rows` -> `window`
- `scmle.api.project.ModalityProject` -> `Modality`
- `scmle.api.project.ModalityProject.checkpoint_path` -> `checkpoint`
- `scmle.api.project.ModalityProject.observed_adapter` -> `observed`
- `scmle.api.project.ModalityProject.output_dir` -> `directory`
- `scmle.api.project.ModalityProject.performance_baseline` -> `baseline`
- `scmle.api.project.ModalityProject.performance_budget` -> `budget`
- `scmle.api.project.ModalityProject.require_independent_ground_truth` -> `independent`
- `scmle.api.project.ModalityProject.signing_key` -> `key`
- `scmle.api.project.Project.estimate_parameters` -> `estimate`
- `scmle.api.project.Project.verify_replay` -> `verify`
- `scmle.api.sequential.Estimation.artifact_path` -> `artifact`
- `scmle.api.sequential.Estimation.output_dir` -> `directory`
- `scmle.api.sequential.Estimation.verify_replay` -> `verify`
- `scmle.artifacts.bundle.archive.Archive.rotate_signing_key` -> `rotate`
- `scmle.artifacts.bundle.archive.Archive.write_interval_members` -> `annex`
- `scmle.artifacts.bundle.core.Core.coverage_report` -> `report`
- `scmle.artifacts.bundle.core.Core.cv_plus` -> `plus`
- `scmle.artifacts.bundle.core.Core.history_lock` -> `lock`
- `scmle.artifacts.bundle.core.Core.read_frame` -> `read`
- `scmle.artifacts.bundle.core.Core.shift_weights` -> `weights`
- `scmle.artifacts.bundle.outputs.Outputs.environment_lock` -> `pin`
- `scmle.artifacts.bundle.outputs.Outputs.export_onnx` -> `export`
- `scmle.artifacts.bundle.provenance.Manifest.decision_threshold` -> `threshold`
- `scmle.artifacts.bundle.provenance.Manifest.environment_lock` -> `lock`
- `scmle.artifacts.bundle.provenance.Manifest.model_name` -> `model`
- `scmle.artifacts.bundle.provenance.Manifest.model_params` -> `params`
- `scmle.artifacts.bundle.provenance.Manifest.model_version` -> `version`
- `scmle.artifacts.bundle.provenance.Manifest.scmle_version` -> `scmle`
- `scmle.artifacts.bundle.seal.verify_signature` -> `verify`
- `scmle.artifacts.claims_audit.custody.check_decision_files` -> `audit`
- `scmle.artifacts.claims_audit.custody.coverage_report_problems` -> `examine`
- `scmle.artifacts.claims_audit.custody.frozen_selection_problem` -> `collate`
- `scmle.artifacts.claims_audit.files.read_optional` -> `read`
- `scmle.artifacts.claims_audit.registration.check_registered` -> `check`
- `scmle.artifacts.claims_audit.seal.check_ledger_head` -> `anchor`
- `scmle.artifacts.claims_audit.seal.stage_two_record_problems` -> `screen`
- `scmle.artifacts.claims_audit.verdict.Verification.run_dir` -> `directory`
- `scmle.artifacts.reproducibility.Comparison.max_abs_difference` -> `discrepancy`
- `scmle.artifacts.reproducibility.Comparison.trials_compared` -> `compared`
- `scmle.artifacts.results.Run.run_dir` -> `directory`
- `scmle.artifacts.results.Run.run_id` -> `identifier`
- `scmle.artifacts.results.Run.selected_model` -> `model`
- `scmle.artifacts.store.Workspace.run_id` -> `run`
- `scmle.artifacts.store.Workspace.write_json` -> `write`
- `scmle.causal.identification.aipw.Estimate.n_input` -> `received`
- `scmle.causal.identification.aipw.difference_in_means` -> `contrast`
- `scmle.causal.identification.attest.Applied.evaluated_on` -> `evaluated`
- `scmle.causal.identification.battery.Replication.p_heterogeneity` -> `heterogeneity`
- `scmle.causal.identification.battery.Replication.pooled_sign` -> `sign`
- `scmle.causal.identification.battery.Replication.same_sign` -> `agreeing`
- `scmle.causal.identification.battery.run_battery` -> `correct`
- `scmle.causal.identification.certified.SubgroupGate` -> `Gate`
- `scmle.causal.identification.certified.SubgroupGate.min_rows` -> `rows`
- `scmle.causal.identification.certified.method_hashes` -> `checksum`
- `scmle.causal.identification.certified.subgroup_gate` -> `gate`
- `scmle.causal.identification.did.Estimate.max_pre_change` -> `drift`
- `scmle.causal.identification.did.Estimate.mean_horizon` -> `horizon`
- `scmle.causal.identification.did.Estimate.n_never` -> `untreated`
- `scmle.causal.identification.did.Estimate.pretrend_p` -> `pretrend`
- `scmle.causal.identification.iv.Estimate.f_stat` -> `fstat`
- `scmle.causal.identification.iv.Estimate.first_stage` -> `stage`
- `scmle.causal.identification.overid.not_testable` -> `abstain`
- `scmle.causal.identification.rd.Estimate.bias_corrected` -> `corrected`
- `scmle.causal.identification.rd.Estimate.density_p` -> `density`
- `scmle.causal.identification.run.adjustment.RandomizedEstimator` -> `Experiment`
- `scmle.causal.identification.run.analysis.Trial.alpha_falsify` -> `falsify`
- `scmle.causal.identification.run.analysis.Trial.alpha_primary` -> `alpha`
- `scmle.causal.identification.run.analysis.design_only` -> `diagnose`
- `scmle.causal.identification.run.estimator.Estimator.alpha_falsify` -> `falsify`
- `scmle.causal.identification.run.estimator.Estimator.single_unit` -> `unit`
- `scmle.causal.identification.run.exogeneity.RdEstimator` -> `Discontinuity`
- `scmle.causal.identification.run.panel.DiD` -> `Differences`
- `scmle.causal.identification.run.strata.subgroup_results` -> `estimate`
- `scmle.causal.identification.select.Plan.chartered_order` -> `chartered`
- `scmle.causal.identification.select.Verdict.missing_assumptions` -> `assumptions`
- `scmle.causal.identification.select.Verdict.missing_design` -> `design`
- `scmle.causal.identification.sensitivity.Sensitivity.rv_alpha` -> `rvalpha`
- `scmle.causal.identification.sensitivity.smd_to_rr` -> `convert`
- `scmle.causal.identification.synth.Estimate.min_p` -> `floor`
- `scmle.causal.identification.synth.Estimate.placebo_ratios` -> `placebos`
- `scmle.causal.identification.synth.ratio_for` -> `gauge`
- `scmle.causal.identification.tier.Inputs.adjustment_checked` -> `checked`
- `scmle.causal.identification.tier.Inputs.battery_gate` -> `gate`
- `scmle.causal.identification.tier.Inputs.battery_passed` -> `passed`
- `scmle.causal.identification.tier.Inputs.battery_ran` -> `ran`
- `scmle.causal.identification.tier.Inputs.design_gates` -> `gates`
- `scmle.causal.identification.tier.Inputs.design_passed` -> `sound`
- `scmle.causal.identification.tier.Inputs.estimated_on_c` -> `confirmatory`
- `scmle.causal.identification.tier.Inputs.interval_gate` -> `interval`
- `scmle.causal.identification.tier.Inputs.negative_control_declared` -> `negative`
- `scmle.causal.identification.tier.Inputs.replication_passed` -> `replicated`
- `scmle.causal.identification.tier.Inputs.sensitivity_gate` -> `sensitivity`
- `scmle.causal.identification.tier.Inputs.sensitivity_holds` -> `holds`
- `scmle.causal.identification.tier.Inputs.single_unit` -> `unit`
- `scmle.causal.identification.tier.Inputs.weak_instrument` -> `instrument`
- `scmle.causal.identification.tier.evidence_shortfalls` -> `diagnose`
- `scmle.cli.build_parser` -> `build`
- `scmle.cli.intake.IngestCommand` -> `Ingest`
- `scmle.contracts.capabilities.axes.ModelFamily` -> `Family`
- `scmle.contracts.capabilities.catalog.Catalog.list_model_families` -> `inventory`
- `scmle.contracts.capabilities.catalog.Catalog.model_families` -> `families`
- `scmle.contracts.capabilities.catalog.Catalog.runtime_environment` -> `environment`
- `scmle.contracts.capabilities.declarations.Capability.evidence_links` -> `links`
- `scmle.contracts.capabilities.declarations.Capability.failure_modes` -> `modes`
- `scmle.contracts.capabilities.declarations.Capability.required_extras` -> `extras`
- `scmle.contracts.capabilities.declarations.Coordinate.model_family` -> `family`
- `scmle.contracts.capabilities.declarations.Declaration.evidence_links` -> `links`
- `scmle.contracts.capabilities.declarations.Declaration.failure_modes` -> `modes`
- `scmle.contracts.capabilities.declarations.Declaration.model_family` -> `family`
- `scmle.contracts.capabilities.declarations.Declaration.required_extras` -> `extras`
- `scmle.contracts.capabilities.declarations.Environment.available_extras` -> `extras`
- `scmle.contracts.capabilities.declarations.Environment.cpu_cores` -> `cores`
- `scmle.contracts.capabilities.declarations.Environment.disk_gb` -> `disk`
- `scmle.contracts.capabilities.declarations.Environment.gpu_available` -> `available`
- `scmle.contracts.capabilities.declarations.Environment.memory_gb` -> `memory`
- `scmle.contracts.capabilities.declarations.Environment.network_available` -> `online`
- `scmle.contracts.capabilities.declarations.Resources.cpu_cores` -> `cores`
- `scmle.contracts.capabilities.declarations.Resources.disk_gb` -> `disk`
- `scmle.contracts.capabilities.declarations.Resources.gpu_required` -> `required`
- `scmle.contracts.capabilities.declarations.Resources.max_rows` -> `rows`
- `scmle.contracts.capabilities.declarations.Resources.memory_gb` -> `memory`
- `scmle.contracts.capabilities.declarations.Resources.network_required` -> `network`
- `scmle.contracts.data.findings.FindingSeverity` -> `Severity`
- `scmle.contracts.data.profiles.Blueprint.extra_inputs` -> `extras`
- `scmle.contracts.data.profiles.Blueprint.high_cardinality` -> `cardinal`
- `scmle.contracts.data.profiles.Curation.cleaning_notes` -> `notes`
- `scmle.contracts.data.profiles.Curation.dropped_columns` -> `dropped`
- `scmle.contracts.data.profiles.Curation.feature_columns` -> `features`
- `scmle.contracts.data.profiles.Curation.profiled_rows` -> `rows`
- `scmle.contracts.data.profiles.Curation.quality_findings` -> `quality`
- `scmle.contracts.data.profiles.Curation.read_seconds` -> `read`
- `scmle.contracts.data.profiles.Curation.release_ready` -> `release`
- `scmle.contracts.data.profiles.Curation.unresolved_blocking_findings` -> `blockers`
- `scmle.contracts.data.profiles.Datasheet.dataset_id` -> `dataset`
- `scmle.contracts.data.profiles.Datasheet.feature_summary` -> `summary`
- `scmle.contracts.data.profiles.Datasheet.generated_at` -> `generated`
- `scmle.contracts.data.profiles.Datasheet.intended_use` -> `use`
- `scmle.contracts.data.profiles.Datasheet.out_of_scope` -> `excluded`
- `scmle.contracts.data.profiles.Datasheet.quality_findings` -> `quality`
- `scmle.contracts.data.profiles.Datasheet.review_status` -> `status`
- `scmle.contracts.data.profiles.Datasheet.snapshot_id` -> `snapshot`
- `scmle.contracts.data.profiles.Portrait.column_statistics` -> `statistics`
- `scmle.contracts.data.profiles.Portrait.dataset_statistics` -> `overview`
- `scmle.contracts.data.profiles.Portrait.feature_plan` -> `plan`
- `scmle.contracts.data.profiles.Portrait.quality_evidence` -> `evidence`
- `scmle.contracts.data.profiles.Portrait.quality_findings` -> `quality`
- `scmle.contracts.data.profiles.Portrait.target_summary` -> `summary`
- `scmle.contracts.data.profiles.Preprocessing.embedding_model` -> `model`
- `scmle.contracts.data.profiles.Preprocessing.high_cardinality` -> `cardinality`
- `scmle.contracts.data.profiles.Preprocessing.log_skewed` -> `skewed`
- `scmle.contracts.data.profiles.Preprocessing.text_encoding` -> `encoding`
- `scmle.contracts.data.provenance.DatasetManifest` -> `Manifest`
- `scmle.contracts.evaluation.parts.Calibration.maximum_error` -> `error`
- `scmle.contracts.evaluation.parts.Equity.required_evidence` -> `evidence`
- `scmle.contracts.evaluation.parts.Explanations.required_evidence` -> `evidence`
- `scmle.contracts.evaluation.parts.Explanations.required_methods` -> `methods`
- `scmle.contracts.evaluation.parts.Fairness.sensitive_columns` -> `sensitive`
- `scmle.contracts.evaluation.parts.Gates.diagnostic_gates` -> `diagnostics`
- `scmle.contracts.evaluation.parts.Gates.fairness_gates` -> `fairness`
- `scmle.contracts.evaluation.parts.Gates.metric_gates` -> `metrics`
- `scmle.contracts.evaluation.parts.Gates.required_evidence` -> `evidence`
- `scmle.contracts.evaluation.parts.Requirement.required_evidence` -> `evidence`
- `scmle.contracts.evaluation.parts.Subgroups.blocking_threshold` -> `blocking`
- `scmle.contracts.evaluation.parts.Subgroups.warning_threshold` -> `warning`
- `scmle.contracts.evaluation.parts.Uncertainty.confidence_level` -> `confidence`
- `scmle.contracts.evaluation.parts.Uncertainty.coverage_target` -> `coverage`
- `scmle.contracts.evaluation.parts.Uncertainty.minimum_rows` -> `rows`
- `scmle.contracts.evaluation.policy.Criteria.primary_metric` -> `metric`
- `scmle.contracts.evaluation.policy.Criteria.small_groups` -> `small`
- `scmle.contracts.evaluation.policy.Registry.list_policies` -> `tabulate`
- `scmle.contracts.evaluation.support.UncertaintyMethod` -> `Method`
- `scmle.contracts.evidence.require_text` -> `require`
- `scmle.contracts.experiments.Trial.evaluation_config` -> `evaluation`
- `scmle.contracts.experiments.Trial.fit_seconds` -> `fit`
- `scmle.contracts.experiments.Trial.fold_scores` -> `folds`
- `scmle.contracts.experiments.Trial.model_name` -> `model`
- `scmle.contracts.experiments.Trial.observed_access` -> `access`
- `scmle.contracts.experiments.Trial.score_mean` -> `score`
- `scmle.contracts.experiments.Trial.score_std` -> `deviation`
- `scmle.contracts.experiments.Trial.train_scores` -> `training`
- `scmle.contracts.experiments.Trial.trial_id` -> `identifier`
- `scmle.contracts.explanations.Clearance.redacted_fields` -> `redacted`
- `scmle.contracts.explanations.Evidence.causal_warning` -> `caveat`
- `scmle.contracts.explanations.Evidence.dataset_snapshot` -> `snapshot`
- `scmle.contracts.explanations.Evidence.evidence_links` -> `links`
- `scmle.contracts.explanations.Evidence.feature_graph` -> `lineage`
- `scmle.contracts.explanations.Evidence.privacy_decision` -> `clearance`
- `scmle.contracts.explanations.Evidence.software_version` -> `software`
- `scmle.contracts.explanations.require_text` -> `require`
- `scmle.contracts.lineage.Graph.add_node` -> `add`
- `scmle.contracts.lineage.Graph.topological_order` -> `order`
- `scmle.contracts.lineage.require_text` -> `require`
- `scmle.contracts.metrics.Formula.response_method` -> `method`
- `scmle.contracts.metrics.Formula.score_function` -> `function`
- `scmle.contracts.metrics.Metric.greater_is_better` -> `maximize`
- `scmle.contracts.metrics.Metric.scorer_name` -> `scoring`
- `scmle.contracts.metrics.PositiveLabelMetric.response_methods` -> `methods`
- `scmle.contracts.metrics.PositiveLabelMetric.score_function` -> `function`
- `scmle.contracts.modalities.Declaration.failure_modes` -> `modes`
- `scmle.contracts.modalities.Declaration.missing_stages` -> `stages`
- `scmle.contracts.modalities.Declaration.required_extras` -> `extras`
- `scmle.contracts.modalities.Declaration.stage_evidence` -> `evidence`
- `scmle.contracts.modalities.Proof.evidence_links` -> `links`
- `scmle.contracts.models.Capabilities.handles_missing` -> `missing`
- `scmle.contracts.models.Capabilities.max_rows` -> `scale`
- `scmle.contracts.models.Capabilities.memory_factor` -> `factor`
- `scmle.contracts.models.Capabilities.native_categorical` -> `categorical`
- `scmle.contracts.models.Capabilities.needs_scaling` -> `scaling`
- `scmle.contracts.models.Capabilities.sparse_input` -> `sparse`
- `scmle.contracts.models.Capabilities.stream_only` -> `streaming`
- `scmle.contracts.models.Model.auto_candidate` -> `candidate`
- `scmle.contracts.models.Model.capability_family` -> `boundary`
- `scmle.contracts.models.Model.conformance_params` -> `params`
- `scmle.contracts.models.Model.monotonic_param` -> `param`
- `scmle.contracts.models.Model.search_space` -> `space`
- `scmle.contracts.observability.Inference.error_category` -> `category`
- `scmle.contracts.observability.Inference.input_fingerprint` -> `fingerprint`
- `scmle.contracts.observability.Inference.latency_ms` -> `latency`
- `scmle.contracts.observability.Inference.redacted_fields` -> `fields`
- `scmle.contracts.observability.Inference.request_id` -> `request`
- `scmle.contracts.observability.Inference.run_id` -> `run`
- `scmle.contracts.observability.Requirements.alert_thresholds` -> `thresholds`
- `scmle.contracts.observability.Requirements.redacted_fields` -> `fields`
- `scmle.contracts.observability.Requirements.required_signals` -> `signals`
- `scmle.contracts.observability.Requirements.retention_days` -> `retention`
- `scmle.contracts.observability.require_text` -> `require`
- `scmle.contracts.observability.validate_timestamp` -> `validate`
- `scmle.contracts.performance.Baseline.max_relative_regression` -> `regression`
- `scmle.contracts.performance.Baseline.reference_runs` -> `runs`
- `scmle.contracts.performance.Budget.max_peak_memory_gb` -> `memory`
- `scmle.contracts.performance.Budget.max_seconds` -> `seconds`
- `scmle.contracts.performance.Comparison.baseline_run_count` -> `baselines`
- `scmle.contracts.performance.Comparison.current_run_id` -> `run`
- `scmle.contracts.performance.Comparison.relative_regressions` -> `regressions`
- `scmle.contracts.performance.parse_timestamp` -> `parse`
- `scmle.contracts.qualification.Certificate.false_alarm_rate` -> `fallout`
- `scmle.contracts.qualification.Certificate.recall_lower_bound` -> `bound`
- `scmle.contracts.reliability.Registry.from_json` -> `parse`
- `scmle.contracts.reliability.SafeOutcome` -> `Expectation`
- `scmle.contracts.serving.Inquiry.expected_schema_digest` -> `schema`
- `scmle.contracts.serving.schema_digest` -> `digest`
- `scmle.contracts.tasks.kinds.Task.is_classification` -> `classification`
- `scmle.decision.anytime.confidence_bound` -> `bound`
- `scmle.decision.anytime.log_wealth_paths` -> `accumulate`
- `scmle.decision.anytime.pseudo_outcomes` -> `transform`
- `scmle.decision.constraints.cuts.Thresholds.development_gap` -> `gap`
- `scmle.decision.constraints.cuts.Thresholds.net_benefit` -> `benefit`
- `scmle.decision.constraints.cuts.Thresholds.target_rate` -> `target`
- `scmle.decision.constraints.cuts.development_gap` -> `contrast`
- `scmle.decision.constraints.rates.base_rates` -> `count`
- `scmle.decision.constraints.rates.check_feasibility` -> `check`
- `scmle.decision.constraints.satisfaction.Satisfaction.max_gap` -> `gap`
- `scmle.decision.constraints.satisfaction.Satisfaction.point_gap` -> `estimate`
- `scmle.decision.constraints.satisfaction.Satisfaction.small_groups` -> `small`
- `scmle.decision.constraints.satisfaction.Satisfaction.upper_bound` -> `upper`
- `scmle.decision.constraints.satisfaction.cluster_satisfaction_test` -> `resample`
- `scmle.decision.design.fixed_horizon_rows` -> `size`
- `scmle.decision.netbenefit.Benefit.treat_all` -> `everyone`
- `scmle.decision.netbenefit.Benefit.useful_range` -> `useful`
- `scmle.decision.netbenefit.FinalNetBenefit` -> `Examiner`
- `scmle.decision.netbenefit.rule_hash` -> `digest`
- `scmle.decision.ope.Estimate.clipped_share` -> `truncation`
- `scmle.decision.ope.Estimate.ess_ratio` -> `ess`
- `scmle.decision.reports.decision_report` -> `report`
- `scmle.decision.reports.file_digest` -> `digest`
- `scmle.decision.reports.policy_value` -> `value`
- `scmle.decision.reports.rollout_design` -> `plan`
- `scmle.decision.rollout.Decision.challenger_units` -> `challenger`
- `scmle.decision.rollout.Decision.log_e` -> `evalues`
- `scmle.decision.rollout.Decision.lower_bound` -> `lower`
- `scmle.decision.rollout.Rollout.challenger_units` -> `assigned`
- `scmle.decision.rollout.Rollout.done_at` -> `stopped`
- `scmle.decision.rollout.Rollout.experiment_id` -> `experiment`
- `scmle.decision.rollout.Watchdog.done_at` -> `stopped`
- `scmle.decision.rollout.Watchdog.new_prob` -> `prob`
- `scmle.decision.rollout.metric_stream` -> `feed`
- `scmle.decision.rollout.metric_values` -> `centre`
- `scmle.decision.rollout.row_hash` -> `digest`
- `scmle.decision.threshold.Thresholding.cost_interval` -> `interval`
- `scmle.decision.threshold.Thresholding.expected_cost` -> `cost`
- `scmle.decision.threshold.Thresholding.stable_range` -> `stable`
- `scmle.decision.threshold.cost_interval` -> `bound`
- `scmle.deploy.contract.references.BundleRef` -> `Bundle`
- `scmle.deploy.contract.references.ImageRef` -> `Image`
- `scmle.deploy.contract.references.SecretRef` -> `Secret`
- `scmle.deploy.contract.references.SecretSource` -> `Source`
- `scmle.deploy.contract.references.require_digest` -> `require`
- `scmle.deploy.contract.references.require_positive` -> `enforce`
- `scmle.deploy.contract.runtime.Provider.supported_architectures` -> `support`
- `scmle.deploy.contract.runtime.Runtime.bundle_digest` -> `digest`
- `scmle.deploy.contract.runtime.Runtime.cpu_limit` -> `limit`
- `scmle.deploy.contract.runtime.Runtime.image_digest` -> `image`
- `scmle.deploy.contract.runtime.Runtime.memory_limit_mb` -> `memory`
- `scmle.deploy.contract.runtime.Runtime.model_version` -> `version`
- `scmle.deploy.contract.runtime.Runtime.read_only_root` -> `immutable`
- `scmle.deploy.contract.runtime.Runtime.run_as_non_root` -> `unprivileged`
- `scmle.deploy.contract.runtime.Runtime.secret_names` -> `secrets`
- `scmle.deploy.contract.runtime.Runtime.spec_digest` -> `spec`
- `scmle.deploy.contract.runtime.conformance_problems` -> `audit`
- `scmle.deploy.control.ControlPlane` -> `Platform`
- `scmle.deploy.control.ControlPlane.set_traffic` -> `route`
- `scmle.deploy.control.RuntimeUnconfirmed` -> `UnconfirmedError`
- `scmle.deploy.gate.Candidate.approved_at` -> `approved`
- `scmle.deploy.gate.Candidate.config_digest` -> `digest`
- `scmle.deploy.gate.Candidate.container_digest` -> `container`
- `scmle.deploy.gate.Candidate.model_digest` -> `reported`
- `scmle.deploy.gate.Candidate.requested_by` -> `requester`
- `scmle.deploy.gate.Candidate.source_commit` -> `commit`
- `scmle.deploy.gate.Candidate.staging_record` -> `record`
- `scmle.deploy.gate.GateDecision` -> `Decision`
- `scmle.deploy.gate.ImageScan` -> `Scan`
- `scmle.deploy.gate.ImageScan.container_digest` -> `digest`
- `scmle.deploy.gate.ImageScan.report_digest` -> `report`
- `scmle.deploy.gate.model_digest_of` -> `fingerprint`
- `scmle.deploy.livetests.http_fetch` -> `fetch`
- `scmle.deploy.livetests.json_headers` -> `prepare`
- `scmle.deploy.livetests.run_checks` -> `check`
- `scmle.deploy.mocks.MetricsSink` -> `Collector`
- `scmle.deploy.mocks.get_object` -> `download`
- `scmle.deploy.observation.Observation.observed_at` -> `observed`
- `scmle.deploy.packaging.write_text` -> `write`
- `scmle.deploy.parity.Goldens.cross_environment` -> `environment`
- `scmle.deploy.parity.Goldens.same_process` -> `process`
- `scmle.deploy.parity.Parity.max_probability_error` -> `error`
- `scmle.deploy.parity.Tolerance.probability_abs` -> `probability`
- `scmle.deploy.parity.read_json` -> `read`
- `scmle.deploy.provenance.bundle_digest` -> `digest`
- `scmle.deploy.record.read_record` -> `read`
- `scmle.deploy.record.write_record` -> `write`
- `scmle.deploy.release.read_json` -> `read`
- `scmle.deploy.release_state.reconcile.ReleaseRegistry` -> `Registry`
- `scmle.deploy.release_state.status.ReleaseState` -> `State`
- `scmle.deploy.release_state.status.RuntimeDisagrees` -> `DisagreementError`
- `scmle.deploy.verify.Verified.bundle_digest` -> `digest`
- `scmle.deploy.verify.Verified.bundle_signed` -> `signed`
- `scmle.deploy.verify.Verified.provenance_verified` -> `verified`
- `scmle.durability.append_text` -> `append`
- `scmle.durability.sync_directory` -> `flush`
- `scmle.durability.write_atomically` -> `write`
- `scmle.explainability.counterfactual.Recourse.max_changes` -> `sparsity`
- `scmle.explainability.quality.Comparison.expected_features` -> `features`
- `scmle.explainability.quality.Comparison.minimum_overlap` -> `overlap`
- `scmle.explainability.quality.Comparison.observed_features` -> `observed`
- `scmle.explainability.quality.Comparison.overlap_score` -> `score`
- `scmle.explainability.quality.Comparison.sample_id` -> `sample`
- `scmle.explainability.quality.Evaluation.fidelity_score` -> `score`
- `scmle.explainability.quality.Evaluation.sample_count` -> `samples`
- `scmle.explainability.quality.Evaluation.stability_score` -> `stability`
- `scmle.explainability.quality.Suite.reference_count` -> `references`
- `scmle.explainability.quality.Suite.sample_count` -> `samples`
- `scmle.explainability.quality.Thresholds.fidelity_minimum` -> `minimum`
- `scmle.explainability.quality.Thresholds.stability_minimum` -> `stability`
- `scmle.explainability.quality.Truth.expected_features` -> `features`
- `scmle.explainability.quality.Truth.minimum_overlap` -> `overlap`
- `scmle.explainability.quality.fidelity_score` -> `score`
- `scmle.governance.deployment_ledger.chain.DeploymentLedger` -> `Ledger`
- `scmle.governance.deployment_ledger.kinds.parse_date` -> `parse`
- `scmle.governance.deployment_ledger.rules.Oversight.apply_open` -> `apply`
- `scmle.governance.deployment_ledger.rules.Oversight.envelope_revoked` -> `revoked`
- `scmle.governance.deployment_ledger.rules.Oversight.envelope_uses` -> `uses`
- `scmle.governance.deployment_ledger.rules.Oversight.system_keys` -> `keys`
- `scmle.governance.envelope.Guard.on_write` -> `observer`
- `scmle.governance.envelope.Guard.verification_keys` -> `keys`
- `scmle.governance.escalation.Threshold.r_star` -> `target`
- `scmle.governance.escalation.risk_coverage` -> `sweep`
- `scmle.governance.keyring.Keyring.from_json` -> `parse`
- `scmle.governance.keyring.parse_timestamp` -> `parse`
- `scmle.governance.keyring.require_text` -> `require`
- `scmle.governance.ledger.observed_access` -> `access`
- `scmle.governance.loop.alarms.Alarms.coverage_test` -> `test`
- `scmle.governance.loop.alarms.Alarms.novelty_test` -> `novelty`
- `scmle.governance.loop.contest.Contest.consecutive_rollbacks` -> `rollbacks`
- `scmle.governance.loop.contest.Contest.rollback_watch` -> `watch`
- `scmle.governance.loop.cycle.Loop.pending_batches` -> `batches`
- `scmle.governance.loop.desk.Desk.halt_reason` -> `reason`
- `scmle.governance.loop.desk.Desk.pending_escalations` -> `survey`
- `scmle.governance.loop.desk.Desk.record_incident` -> `record`
- `scmle.governance.loop.guard.Gatekeeper.act_on_unverified` -> `act`
- `scmle.governance.loop.guard.Gatekeeper.amend_policy` -> `amend`
- `scmle.governance.loop.guard.Gatekeeper.change_label_policy` -> `relabel`
- `scmle.governance.loop.guard.Gatekeeper.move_champion` -> `move`
- `scmle.governance.loop.guard.Gatekeeper.reopen_sealed` -> `reopen`
- `scmle.governance.loop.memory.Memory.consecutive_rollbacks` -> `rollbacks`
- `scmle.governance.loop.memory.Memory.escalation_batch` -> `escalation`
- `scmle.governance.loop.memory.Memory.halt_reason` -> `reason`
- `scmle.governance.loop.memory.Memory.halted_by_state` -> `frozen`
- `scmle.governance.loop.memory.Memory.novelty_test` -> `novelty`
- `scmle.governance.loop.memory.Memory.rollback_watch` -> `watch`
- `scmle.governance.loop.memory.Memory.save_state` -> `save`
- `scmle.governance.loop.memory.Memory.verification_keys` -> `keys`
- `scmle.governance.loop.risk.Risk.write_label_mechanism` -> `declare`
- `scmle.governance.model_card.Card.dataset_id` -> `dataset`
- `scmle.governance.model_card.Card.evidence_artifacts` -> `artifacts`
- `scmle.governance.model_card.Card.feature_names` -> `features`
- `scmle.governance.model_card.Card.from_run` -> `assemble`
- `scmle.governance.model_card.Card.generated_at` -> `generated`
- `scmle.governance.model_card.Card.intended_use` -> `use`
- `scmle.governance.model_card.Card.model_fingerprint` -> `fingerprint`
- `scmle.governance.model_card.Card.model_name` -> `model`
- `scmle.governance.model_card.Card.model_version` -> `version`
- `scmle.governance.model_card.Card.out_of_scope` -> `excluded`
- `scmle.governance.model_card.Card.review_status` -> `status`
- `scmle.governance.model_card.Card.snapshot_id` -> `snapshot`
- `scmle.governance.model_card.Card.support_status` -> `support`
- `scmle.governance.never_list.AttestationRequired` -> `UnattestedError`
- `scmle.governance.never_list.AttestationRequired.escalation_id` -> `escalation`
- `scmle.governance.never_list.Guard.on_write` -> `observer`
- `scmle.governance.never_list.Guard.single_use` -> `use`
- `scmle.governance.never_list.Guard.verification_keys` -> `keys`
- `scmle.governance.registry.ModelRegistryStore` -> `Registry`
- `scmle.governance.registry.Sanction.approved_at` -> `approved`
- `scmle.governance.registry.Sanction.content_id` -> `content`
- `scmle.governance.registry.Store.read_index` -> `read`
- `scmle.governance.registry.Store.write_index` -> `write`
- `scmle.governance.reliability.Emission.evidence_type` -> `kind`
- `scmle.governance.reliability.Emission.observed_outcome` -> `outcome`
- `scmle.governance.reliability.Harness.artifact_root` -> `root`
- `scmle.governance.reliability.Harness.execution_id` -> `execution`
- `scmle.governance.reliability.Harness.recorded_at` -> `recorded`
- `scmle.governance.reliability.Harness.write_atomically` -> `write`
- `scmle.governance.review.Signoff.verify_signature` -> `verify`
- `scmle.governance.review.require_artifact_digests` -> `enforce`
- `scmle.governance.review.require_text` -> `require`
- `scmle.governance.sbom.source_timestamp` -> `timestamp`
- `scmle.governance.uncertainty_feed.UncertaintyFeed` -> `Feed`
- `scmle.optimization.optimizers.Optimizer.greater_is_better` -> `maximize`
- `scmle.preparation.multitarget.MultiLabelEstimator` -> `Multilabel`
- `scmle.preparation.preprocessing.build_preprocessor` -> `build`
- `scmle.preparation.preprocessing.default_options` -> `default`
- `scmle.preparation.pseudo_labeling.Outcome.pseudo_rows` -> `pseudo`
- `scmle.preparation.resampling.DensityWeightedRegressor` -> `Density`
- `scmle.preparation.resampling.RandomOverSampler` -> `Oversampler`
- `scmle.preparation.resampling.RandomUnderSampler` -> `Undersampler`
- `scmle.preparation.selection.SparseSelector` -> `Selector`
- `scmle.preparation.strategies.features.Features.log_skewed` -> `skewed`
- `scmle.preparation.strategies.rebalancing.Adasyn.sampler_name` -> `sampler`
- `scmle.preparation.strategies.rebalancing.Copula.resampler_class` -> `resampler`
- `scmle.preparation.strategies.rebalancing.Smote.min_features` -> `minimum`
- `scmle.preparation.survival.EventAwareEstimator` -> `Estimator`
- `scmle.preparation.synthesis.Copula.missing_rates` -> `rates`
- `scmle.preparation.synthesis.Copula.sorted_values` -> `ordered`
- `scmle.preparation.synthesis.CopulaOverSampler.generator_class` -> `generator`
- `scmle.preparation.synthesis.GeneratorOverSampler` -> `Generator`
- `scmle.preparation.uplift.TreatmentAwareEstimator` -> `Estimator`
- `scmle.preparation.wrappers.FitParamsClassifier` -> `Forwarder`
- `scmle.preparation.wrappers.FlatPredictionClassifier` -> `Flattener`
- `scmle.rehearsal.demo.client.post_json` -> `post`
- `scmle.rehearsal.faults.catalogue.run_all` -> `rehearse`
- `scmle.rehearsal.faults.crashes.job_interruption` -> `resume`
- `scmle.rehearsal.faults.crashes.process_kill` -> `process`
- `scmle.rehearsal.faults.harness.export_service` -> `export`
- `scmle.rehearsal.faults.outages.object_store_loss` -> `disconnect`
- `scmle.rehearsal.faults.release.bad_release` -> `restore`
- `scmle.rehearsal.faults.service.Client.longest_gap` -> `gap`
- `scmle.rehearsal.faults.service.Client.stop_flag` -> `halt`
- `scmle.rehearsal.faults.service.corrupted_bundle` -> `bundle`
- `scmle.rehearsal.local_faults.interruptions.Interruptions.run_process_death` -> `kill`
- `scmle.rehearsal.local_faults.interruptions.Interruptions.run_retry_exhaustion` -> `exhaust`
- `scmle.rehearsal.local_faults.interruptions.Interruptions.run_stale_checkpoint` -> `rebind`
- `scmle.rehearsal.local_faults.interruptions.Interruptions.run_timeout` -> `expire`
- `scmle.rehearsal.local_faults.interruptions.Interruptions.run_worker_loss` -> `lose`
- `scmle.rehearsal.local_faults.provenance.Provenance.run_changed_snapshot` -> `mutate`
- `scmle.rehearsal.local_faults.provenance.Provenance.run_duplicate_event` -> `duplicate`
- `scmle.rehearsal.local_faults.provenance.Provenance.run_incomplete_lineage` -> `orphan`
- `scmle.rehearsal.local_faults.provenance.Provenance.run_invalid_signature` -> `forge`
- `scmle.rehearsal.local_faults.provenance.Provenance.run_rejected_approval` -> `reject`
- `scmle.rehearsal.local_faults.resources.Resources.run_corrupt_artifact` -> `corrupt`
- `scmle.rehearsal.local_faults.resources.Resources.run_dependency_mismatch` -> `mismatch`
- `scmle.rehearsal.local_faults.resources.Resources.run_disk_full` -> `fill`
- `scmle.rehearsal.local_faults.resources.Resources.run_memory_exhaustion` -> `starve`
- `scmle.rehearsal.local_faults.resources.Resources.run_partial_write` -> `truncate`
- `scmle.rehearsal.local_faults.workspace.Workspace.write_json` -> `write`
- `scmle.runners.base.job.CostBudget` -> `Budget`
- `scmle.runners.base.job.CostRate` -> `Rate`
- `scmle.runners.base.job.Job.project_digest` -> `fingerprint`
- `scmle.runners.base.job.Job.run_id` -> `identifier`
- `scmle.runners.base.job.Job.timeout_seconds` -> `timeout`
- `scmle.runners.base.ledger.RunManifest` -> `Manifest`
- `scmle.runners.base.runner.Runner.poll_seconds` -> `interval`
- `scmle.runners.base.runner.Runner.serving_identity` -> `identity`
- `scmle.runners.base.runner.Runner.stop_reason` -> `reason`
- `scmle.runners.checkpoint.CheckpointStore` -> `Store`
- `scmle.runners.checkpoint.content_digest` -> `checksum`
- `scmle.runners.local.Context.run_id` -> `run`
- `scmle.runners.project.run_project` -> `project`
- `scmle.runners.roles.Role.allows_read` -> `read`
- `scmle.runners.roles.RoleDeniedError` -> `DeniedError`
- `scmle.runners.roles.RoleStore` -> `Store`
- `scmle.runners.roles.RoleStore.list_objects` -> `catalog`
- `scmle.runners.roles.RoleStore.need_read` -> `read`
- `scmle.runners.roles.check_distinct` -> `check`
- `scmle.runners.roles.check_separation` -> `separate`
- `scmle.security.access.Config.audit_file` -> `audit`
- `scmle.security.access.Config.hs256_secret` -> `secret`
- `scmle.security.access.Config.keys_file` -> `jwks`
- `scmle.security.access.Config.revoked_file` -> `revocations`
- `scmle.security.access.DeniedError.retry_after` -> `backoff`
- `scmle.security.access.Gateway.failure_limiter` -> `throttle`
- `scmle.security.access.RateLimiter` -> `Limiter`
- `scmle.security.access.gateway_from_environment` -> `assemble`
- `scmle.security.access.require_authentication_for` -> `insist`
- `scmle.security.remote.Keystore.allow_http` -> `http`
- `scmle.security.remote.Keystore.fetched_at` -> `fetched`
- `scmle.security.remote.Keystore.max_stale` -> `staleness`
- `scmle.security.remote.Keystore.min_refresh` -> `cooldown`
- `scmle.security.remote.Keystore.refresh_started` -> `started`
- `scmle.security.remote.Revocations.allow_http` -> `http`
- `scmle.security.remote.Revocations.fetched_at` -> `fetched`
- `scmle.security.remote.Revocations.max_stale` -> `staleness`
- `scmle.security.tokens.Key.not_before` -> `activation`
- `scmle.security.tokens.Keystore.from_file` -> `read`
- `scmle.security.tokens.Principal.token_id` -> `token`
- `scmle.security.tokens.RevocationList` -> `Revocations`
- `scmle.security.tokens.RevocationList.from_file` -> `read`
- `scmle.security.tokens.RevocationList.key_ids` -> `keys`
- `scmle.security.tokens.Verifier.tenant_claim` -> `claim`
- `scmle.security.tokens.sign_hs256` -> `sign`
- `scmle.storage.conformance.check_delete` -> `check`
- `scmle.storage.conformance.run_conformance` -> `certify`
- `scmle.storage.mlflow_store.MlflowExperimentStore` -> `Mlflow`
- `scmle.storage.mlflow_store.MlflowExperimentStore.experiment_id` -> `experiment`
- `scmle.storage.objectstore.LocalObjectStore` -> `Disk`
- `scmle.storage.objectstore.ObjectMeta` -> `Metadata`
- `scmle.storage.objectstore.RetryingStore` -> `Retrier`
- `scmle.storage.objectstore.TransientStoreError` -> `TransientError`
- `scmle.storage.stores.SqliteExperimentStore` -> `Sqlite`
- `scmle.trail.inputs.sign_inputs` -> `sign`
- `scmle.trail.records.read_json` -> `read`
- `scmle.trail.records.read_lines` -> `scan`
- `scmle.trail.records.write_json` -> `write`
- `scmle.trail.trace.evidence.Evidence.content_id` -> `content`
- `scmle.trail.trace.evidence.Evidence.run_id` -> `run`
- `scmle.trail.trace.planning.Planning.charter_hash` -> `charter`
- `scmle.trail.trace.reader.Reader.charter_hash` -> `charter`
- `scmle.trail.trace.reader.Reader.content_id` -> `content`
- `scmle.trail.trace.reader.Reader.run_id` -> `run`
- `scmle.api.project.Definition.memory_budget_gb` -> `memory`
- `scmle.api.project.Definition.memory_limit_gb` -> `limit`
- `scmle.api.project.Definition.time_as_feature` -> `temporal`
- `scmle.contracts.tasks.config.Config.charter_path` -> `charter`
- `scmle.contracts.tasks.config.Config.check_cross_field_rules` -> `check`
- `scmle.contracts.tasks.config.Config.config_hash` -> `digest`
- `scmle.contracts.tasks.config.Config.confirmation_failure_policy` -> `failure`
- `scmle.contracts.tasks.config.Config.confirmation_rule` -> `confirmation`
- `scmle.contracts.tasks.config.Config.feature_graph` -> `derivation`
- `scmle.contracts.tasks.config.Config.leakage_attestations` -> `attestations`
- `scmle.contracts.tasks.config.Config.leakage_policy` -> `leakage`
- `scmle.contracts.tasks.config.Config.ledger_rule` -> `ledger`
- `scmle.contracts.tasks.config.Config.primary_metric` -> `primary`
- `scmle.contracts.tasks.config.check_multi_target_rules` -> `targeted`
- `scmle.contracts.tasks.config.check_streaming_and_fairness_rules` -> `streamed`
- `scmle.contracts.tasks.config.check_survival_and_ordinal_rules` -> `ordered`
- `scmle.contracts.tasks.sections.Candidates.exclude_families` -> `families`
- `scmle.contracts.tasks.sections.Candidates.exclude_models` -> `models`
- `scmle.contracts.tasks.sections.Candidates.experimental_models` -> `experimental`
- `scmle.contracts.tasks.sections.Dataset.baseline_column` -> `baseline`
- `scmle.contracts.tasks.sections.Dataset.baseline_subject` -> `comparator`
- `scmle.contracts.tasks.sections.Dataset.embedding_model` -> `embedder`
- `scmle.contracts.tasks.sections.Dataset.event_column` -> `event`
- `scmle.contracts.tasks.sections.Dataset.excluded_columns` -> `excluded`
- `scmle.contracts.tasks.sections.Dataset.feature_delays` -> `delays`
- `scmle.contracts.tasks.sections.Dataset.forecast_calendar` -> `calendar`
- `scmle.contracts.tasks.sections.Dataset.forecast_lags` -> `lags`
- `scmle.contracts.tasks.sections.Dataset.forecast_windows` -> `windows`
- `scmle.contracts.tasks.sections.Dataset.framing_draft` -> `draft`
- `scmle.contracts.tasks.sections.Dataset.group_column` -> `group`
- `scmle.contracts.tasks.sections.Dataset.id_columns` -> `identifiers`
- `scmle.contracts.tasks.sections.Dataset.ingest_plan` -> `ingest`
- `scmle.contracts.tasks.sections.Dataset.logged_action_column` -> `action`
- `scmle.contracts.tasks.sections.Dataset.memory_budget_gb` -> `memory`
- `scmle.contracts.tasks.sections.Dataset.monotonic_constraints` -> `monotonic`
- `scmle.contracts.tasks.sections.Dataset.ordinal_order` -> `order`
- `scmle.contracts.tasks.sections.Dataset.propensity_column` -> `propensity`
- `scmle.contracts.tasks.sections.Dataset.pseudo_label_confidence` -> `confidence`
- `scmle.contracts.tasks.sections.Dataset.query_column` -> `query`
- `scmle.contracts.tasks.sections.Dataset.reference_uri` -> `reference`
- `scmle.contracts.tasks.sections.Dataset.seasonal_period` -> `period`
- `scmle.contracts.tasks.sections.Dataset.sensitive_columns` -> `sensitive`
- `scmle.contracts.tasks.sections.Dataset.text_encoding` -> `encoding`
- `scmle.contracts.tasks.sections.Dataset.time_as_feature` -> `temporal`
- `scmle.contracts.tasks.sections.Dataset.time_column` -> `time`
- `scmle.contracts.tasks.sections.Dataset.treatment_column` -> `treatment`
- `scmle.contracts.tasks.sections.Dataset.unavailable_at_prediction` -> `unavailable`
- `scmle.contracts.tasks.sections.Dataset.value_column` -> `value`
- `scmle.contracts.tasks.sections.Dataset.weight_column` -> `weight`
- `scmle.contracts.tasks.sections.Parity.max_accuracy_cost` -> `cost`
- `scmle.contracts.tasks.sections.Parity.min_reduction` -> `reduction`
- `scmle.contracts.tasks.sections.Parity.trigger_gap` -> `trigger`
- `scmle.contracts.tasks.sections.Problem.success_criteria` -> `criteria`
- `scmle.contracts.tasks.sections.Resources.cluster_address` -> `cluster`
- `scmle.contracts.tasks.sections.Resources.cpu_limit` -> `cpu`
- `scmle.contracts.tasks.sections.Resources.memory_limit_gb` -> `memory`
- `scmle.contracts.tasks.sections.Resources.time_budget_seconds` -> `budget`
- `scmle.contracts.tasks.sections.Search.configs_per_model` -> `configurations`
- `scmle.contracts.tasks.sections.Search.prune_fraction` -> `discard`
- `scmle.contracts.tasks.sections.Search.top_models` -> `leaders`
- `scmle.contracts.tasks.sections.Selection.bayesian_confidence` -> `credibility`
- `scmle.contracts.tasks.sections.Selection.bias_variance_replicates` -> `replicates`
- `scmle.contracts.tasks.sections.Selection.latency_safety_factor` -> `headroom`
- `scmle.contracts.tasks.sections.Selection.max_candidates_checked` -> `depth`
- `scmle.contracts.tasks.sections.Selection.max_model_mb` -> `size`
- `scmle.contracts.tasks.sections.Selection.max_p95_latency_ms` -> `latency`
- `scmle.contracts.tasks.sections.Selection.nested_cv` -> `nested`
- `scmle.contracts.tasks.sections.Selection.pareto_tolerance` -> `slack`
- `scmle.contracts.tasks.sections.Selection.sensitivity_repeats` -> `repeats`
- `scmle.contracts.tasks.sections.Selection.tie_breaker` -> `tiebreaker`
- `scmle.contracts.tasks.sections.Selection.tie_tolerance` -> `tolerance`
- `scmle.contracts.tasks.sections.Strategies.top_models` -> `leaders`
- `scmle.contracts.tasks.sections.Threshold.false_negative_cost` -> `miss`
- `scmle.contracts.tasks.sections.Threshold.false_positive_cost` -> `alarm`
- `scmle.contracts.tasks.sections.Threshold.threshold_objective` -> `objective`
- `scmle.contracts.tasks.sections.Validation.embargo_rows` -> `embargo`
- `scmle.contracts.tasks.sections.Validation.horizon_rows` -> `horizon`
- `scmle.contracts.tasks.sections.Validation.test_fraction` -> `test`
- `scmle.contracts.tasks.sections.Validation.window_rows` -> `window`
- `scmle.assurance.admissibility.rules.decide_graph_rule` -> `trace`
- `scmle.assurance.admissibility.screen.screen_table` -> `vet`
- `scmle.assurance.charter.contracts.specification.Charter.format_version` -> `edition`
- `scmle.assurance.custody.vault.SealedTestSet` -> `Vault`
- `scmle.assurance.detectors.missingness.Sensitivity.flip_delta` -> `flip`
- `scmle.assurance.detectors.missingness.Sensitivity.inside_range` -> `flipped`
- `scmle.assurance.ingest.grain.is_key` -> `identifying`
- `scmle.assurance.ledger.budget.Confirmation.alpha_confirm` -> `alpha`
- `scmle.assurance.robustness.shift.permutation_p_value` -> `rank`
- `scmle.data.catalog.inspection.frame_for_mapping` -> `assemble`
- `scmle.data.catalog.inspection.frame_for_pandas` -> `adopt`
- `scmle.data.embedding.Embedder.encoded_last_` -> `encoded_`
- `scmle.data.modalities.geospatial.evidence.Features.feature_ids` -> `identifiers`
- `scmle.data.modalities.geospatial.evidence.Features.feature_names` -> `names`
- `scmle.data.modalities.geospatial.topology.permutation_p_value` -> `permute`
- `scmle.data.modalities.graph.evidence.Features.feature_names` -> `names`
- `scmle.data.modalities.graph.evidence.Features.node_ids` -> `identifiers`
- `scmle.data.modalities.graph.evidence.Partition.withheld_edges` -> `withheld`
- `scmle.data.readers.connectors.database.DbApiConnector` -> `Database`
- `scmle.data.readers.connectors.stream.StreamingObjectStoreConnector` -> `Stream`
- `scmle.data.store.snapshot.Contract.key_columns` -> `keys`
- `scmle.data.validation.columns.Categorical.high_cardinality_transformer` -> `compress`
- `scmle.evaluation.confidence.selection_optimism` -> `inflation`
- `scmle.evaluation.conformal.ConformalCalibrator` -> `Calibrator`
- `scmle.evaluation.conformal.Margins.class_margins` -> `margins`
- `scmle.evaluation.conformal.weighted_margins` -> `quantiles`
- `scmle.evaluation.conformal.weighted_quantile` -> `quantile`
- `scmle.evaluation.forecast.mean_absolute_error` -> `mae`
- `scmle.evaluation.longitudinal.weighting.effective_sample_size` -> `kish`
- `scmle.evaluation.metrics.positive_label` -> `positive`
- `scmle.evaluation.multitarget.r2_mean` -> `r2`
- `scmle.evaluation.ordinal.quadratic_weighted_kappa` -> `kappa`
- `scmle.evaluation.parameter_estimation.audit.reference_hierarchical_reml` -> `mirror`
- `scmle.evaluation.parameter_estimation.bayesian.reference_bayesian_ate` -> `ate`
- `scmle.evaluation.parameter_estimation.bayesian.reference_bayesian_linear` -> `conjugate`
- `scmle.evaluation.parameter_estimation.causal.fit_ipw_ate` -> `ipw`
- `scmle.evaluation.parameter_estimation.config.Config.check_causal_policy` -> `causal`
- `scmle.evaluation.parameter_estimation.config.Config.check_hierarchical_only_fields` -> `confine`
- `scmle.evaluation.parameter_estimation.continuous.fit_treatment_density` -> `density`
- `scmle.evaluation.parameter_estimation.hierarchical.fit_hierarchical_linear` -> `pool`
- `scmle.evaluation.parameter_estimation.linear.covariance_matrix` -> `covariance`
- `scmle.evaluation.parameter_estimation.linear.fit_logistic_estimator` -> `logistic`
- `scmle.evaluation.parameter_estimation.references.reference_aipw_ate` -> `augmented`
- `scmle.evaluation.parameter_estimation.references.reference_cross_fitted_aipw_ate` -> `crossfit`
- `scmle.evaluation.parameter_estimation.references.reference_ipw_ate` -> `horvitz`
- `scmle.evaluation.proper_scores.crps_from_quantiles` -> `crps`
- `scmle.evaluation.proper_scores.pinball_loss` -> `pinball`
- `scmle.evaluation.ranking.mean_ndcg` -> `ndcg`
- `scmle.evaluation.ranking.mean_reciprocal_rank` -> `mrr`
- `scmle.evaluation.sequential.weighting.effective_sample_size` -> `kish`
- `scmle.evaluation.shift_weights.effective_sample_size` -> `kish`
- `scmle.evaluation.uplift.qini_coefficient` -> `qini`
- `scmle.evaluation.uplift.qini_curve` -> `gains`
- `scmle.models.deeplearning.engines.descent.Descent.lbfgs_step` -> `lbfgs`
- `scmle.models.deeplearning.engines.heads.Regressor.target_mean_` -> `mean_`
- `scmle.models.deeplearning.engines.heads.Regressor.target_scale_` -> `scale_`
- `scmle.models.deeplearning.estimators.NetworkEstimator.state_id_` -> `token_`
- `scmle.models.deeplearning.estimators.Settings.explanation_contract` -> `explanation`
- `scmle.models.deeplearning.estimators.Settings.inference_contract` -> `inference`
- `scmle.models.deeplearning.estimators.Settings.model_contract` -> `contract`
- `scmle.models.deeplearning.estimators.Tabpfn.state_id_` -> `token_`
- `scmle.models.deeplearning.foundation.Learner.train_features_` -> `features_`
- `scmle.models.deeplearning.foundation.Learner.train_target_` -> `target_`
- `scmle.models.deeplearning.jepa.Embedder.explanation_contract` -> `explanation`
- `scmle.models.deeplearning.jepa.Embedder.inference_contract` -> `inference`
- `scmle.models.deeplearning.jepa.Embedder.model_contract` -> `contract`
- `scmle.models.deeplearning.keras_engine.Regressor.target_mean_` -> `mean_`
- `scmle.models.deeplearning.keras_engine.Regressor.target_scale_` -> `scale_`
- `scmle.models.thresholds.Segmenter.default_threshold` -> `fallback`
- `scmle.models.uplift.estimators.Cross.control_effect_` -> `control_`
- `scmle.models.uplift.estimators.Cross.treated_effect_` -> `treated_`
- `scmle.serving.modality.ModalityHttpServing` -> `Service`
- `scmle.monitoring.labels.is_matured` -> `matured`
- `scmle.monitoring.monitor.Thresholds.high_drift_feature_share` -> `breadth`
- `scmle.monitoring.monitor.Thresholds.min_labeled_rows` -> `labels`
- `scmle.monitoring.monitor.Thresholds.performance_tolerance` -> `tolerance`
- `scmle.monitoring.monitor.Thresholds.psi_high` -> `high`
- `scmle.monitoring.monitor.Thresholds.psi_moderate` -> `moderate`
- `scmle.monitoring.monitor.Thresholds.unseen_category_rate` -> `unseen`
- `scmle.operations.continuous.policies.Policy.cooldown_batches` -> `cooldown`
- `scmle.operations.continuous.policies.Policy.max_age_days` -> `staleness`
- `scmle.operations.continuous.policies.Policy.min_outcomes` -> `outcomes`
- `scmle.operations.lifecycle.Cadence.cooldown_rows` -> `cooldown`
- `scmle.operations.lifecycle.Cadence.min_rows` -> `rows`
- `scmle.operations.lifecycle.Outcome.restored_version` -> `restored`
- `scmle.operations.lifecycle.Outcome.rolled_back` -> `reverted`
- `scmle.operations.lifecycle.Trigger.min_rows` -> `rows`
- `scmle.operations.lifecycle.Verdict.promoted_version` -> `promoted`
- `scmle.operations.recovery.Fault.cloud_needs` -> `requirements`
- `scmle.operations.recovery.Fault.local_limits` -> `caveats`
- `scmle.operations.spool.Spool.batch_size` -> `size`
- `scmle.pipeline.inspection.Inspection.leakage_screen` -> `screen`
- `scmle.pipeline.kinds.experimental_tabular_capability` -> `preview`
- `scmle.pipeline.modality_lifecycle.containers.Cancellation.is_cancelled` -> `cancelled`
- `scmle.pipeline.modality_lifecycle.plans.Plan.package_target` -> `package`
- `scmle.pipeline.modality_lifecycle.plans.Plan.report_target` -> `report`
- `scmle.pipeline.stages.exploration.coverage_on_confirmation` -> `confirmatory`
- `scmle.pipeline.stages.screening.Screening.enforce_leakage_policy` -> `enforce`
- `scmle.runtime.resource_observation.observe_memory_gb` -> `memory`
- `scmle.workflow.definition.Schedule.catch_up` -> `backfill`
- `scmle.workflow.definition.Schedule.interval_seconds` -> `interval`
- `scmle.workflow.definition.Schedule.max_catch_up` -> `burst`
- `scmle.workflow.definition.Schedule.start_epoch` -> `start`
- `scmle.artifacts.store.Workspace.write_text` -> `save`
- `scmle.causal.identification.aipw.effective_sample_size` -> `kish`
- `scmle.causal.identification.overid.hansen_j` -> `hansen`
- `scmle.causal.identification.run.exogeneity.Instrument.controls_columns` -> `covariates`
- `scmle.cli.governance.Claims.run_list` -> `tabulate`
- `scmle.cli.governance.Claims.run_show` -> `show`
- `scmle.cli.governance.Claims.run_verify` -> `verify`
- `scmle.cli.governance.Loop.run_init` -> `init`
- `scmle.cli.governance.Loop.run_mature` -> `mature`
- `scmle.cli.governance.Loop.run_observe` -> `observe`
- `scmle.cli.governance.Loop.run_pending` -> `pending`
- `scmle.cli.governance.Loop.run_reply` -> `reply`
- `scmle.cli.governance.Loop.run_step` -> `step`
- `scmle.cli.governance.Loop.run_verify` -> `verify`
- `scmle.cli.intake.Charter.run_check` -> `check`
- `scmle.cli.intake.Charter.run_init` -> `init`
- `scmle.cli.intake.Charter.run_sign` -> `sign`
- `scmle.cli.rollout.Deployment.run_gate` -> `gate`
- `scmle.cli.rollout.Deployment.run_live` -> `live`
- `scmle.cli.rollout.Deployment.run_model_digest` -> `digest`
- `scmle.cli.rollout.Deployment.run_reconcile` -> `reconcile`
- `scmle.cli.rollout.Deployment.run_verify_record` -> `audit`
- `scmle.cli.rollout.Operation.run_grant` -> `grant`
- `scmle.cli.rollout.Operation.run_halt` -> `halt`
- `scmle.cli.rollout.Operation.run_revoke` -> `revoke`
- `scmle.cli.rollout.Operation.run_status` -> `status`
- `scmle.cli.rollout.Operation.run_tick` -> `tick`
- `scmle.cli.training.ProjectCommand` -> `Builder`
- `scmle.contracts.artifacts.Conformance.missing_value_counts` -> `gaps`
- `scmle.contracts.artifacts.Conformance.unseen_categories` -> `unseen`
- `scmle.contracts.data.profiles.Blueprint.binary_outcome` -> `binary`
- `scmle.contracts.data.profiles.Blueprint.embedding_model` -> `embedder`
- `scmle.contracts.data.profiles.Blueprint.event_column` -> `event`
- `scmle.contracts.data.profiles.Blueprint.group_column` -> `group`
- `scmle.contracts.data.profiles.Blueprint.informative_missing` -> `informative`
- `scmle.contracts.data.profiles.Blueprint.ordinal_levels` -> `levels`
- `scmle.contracts.data.profiles.Blueprint.query_column` -> `query`
- `scmle.contracts.data.profiles.Blueprint.target_columns` -> `targets`
- `scmle.contracts.data.profiles.Blueprint.text_encoding` -> `encoding`
- `scmle.contracts.data.profiles.Blueprint.time_column` -> `timestamp`
- `scmle.contracts.data.profiles.Blueprint.treatment_column` -> `treatment`
- `scmle.contracts.data.profiles.Blueprint.value_column` -> `value`
- `scmle.contracts.data.profiles.Blueprint.weight_column` -> `weight`
- `scmle.contracts.data.profiles.Curation.risk_findings` -> `risks`
- `scmle.contracts.data.profiles.Curation.source_rows` -> `source`
- `scmle.contracts.data.profiles.Datasheet.risk_findings` -> `risks`
- `scmle.contracts.data.profiles.Portrait.risk_findings` -> `risks`
- `scmle.contracts.experiments.Precedent.cv_score` -> `score`
- `scmle.contracts.experiments.Precedent.data_hash` -> `digest`
- `scmle.contracts.experiments.Precedent.dataset_id` -> `dataset`
- `scmle.contracts.experiments.Precedent.run_id` -> `run`
- `scmle.contracts.experiments.Precedent.selected_model` -> `model`
- `scmle.contracts.experiments.Precedent.selected_strategy` -> `strategy`
- `scmle.contracts.explanations.Evidence.validate_causal_warning` -> `caution`
- `scmle.contracts.explanations.Evidence.validate_limitations` -> `qualify`
- `scmle.contracts.explanations.Evidence.validate_timestamp` -> `anchor`
- `scmle.contracts.metrics.PositiveLabelMetric` -> `Binary`
- `scmle.contracts.models.Model.is_available` -> `available`
- `scmle.decision.anytime.Martingale.log_e` -> `growth`
- `scmle.decision.anytime.Martingale.max_log_e` -> `peak`
- `scmle.decision.design.srm_log_bayes_factor` -> `weigh`
- `scmle.decision.rollout.Rollout.primary_z` -> `zscores`
- `scmle.deploy.provenance.file_digest` -> `fingerprint`
- `scmle.deploy.provenance.manifest_digest` -> `identify`
- `scmle.deploy.provenance.sha256_digest` -> `checksum`
- `scmle.governance.attestation.Attestation.from_records` -> `assemble`
- `scmle.governance.escalation.binomial_p_value` -> `binomial`
- `scmle.governance.loop.guard.Gatekeeper.delete_or_send` -> `expel`
- `scmle.governance.loop.terms.Hooks.open_incident` -> `incident`
- `scmle.optimization.optimizers.Optimizer.is_available` -> `available`
- `scmle.optimization.optimizers.suggest_float` -> `draw`
- `scmle.optimization.optimizers.suggest_int` -> `count`
- `scmle.preparation.resampling.PreprocessedResamplingClassifier` -> `Preprocessed`
- `scmle.preparation.resampling.ResamplingClassifier` -> `Resampled`
- `scmle.preparation.strategies.features.IterativeImputation` -> `Iterative`
- `scmle.preparation.strategies.rebalancing.PlainSmote` -> `Classic`
- `scmle.rehearsal.faults.service.incompatible_schema` -> `reshape`
- `scmle.rehearsal.faults.service.invalid_credentials` -> `impersonate`
- `scmle.runners.base.job.Budget.max_cost` -> `ceiling`
- `scmle.runners.base.job.Ticket.job_id` -> `identifier`
- `scmle.security.access.is_loopback` -> `local`
- `scmle.storage.conformance.check_binary_and_empty` -> `survive`
- `scmle.storage.conformance.check_if_absent` -> `create`
- `scmle.storage.conformance.check_if_absent_race` -> `stampede`
- `scmle.storage.conformance.check_if_version` -> `swap`
- `scmle.storage.conformance.check_if_version_race` -> `contend`
- `scmle.storage.conformance.check_isolation` -> `isolate`
- `scmle.storage.conformance.check_key_rules` -> `refuse`
- `scmle.storage.conformance.check_large` -> `scale`
- `scmle.storage.conformance.check_listing` -> `scan`
- `scmle.storage.conformance.check_missing` -> `miss`
- `scmle.storage.conformance.check_overwrite` -> `overwrite`
- `scmle.storage.conformance.check_round_trip` -> `retrieve`

## Owner rules (Wave B super-round 1)

Module functions moved onto the class that owns their data, serialisers
renamed to `encode`/`decode` and module loggers renamed to `logger`. The
new name is the method on its class (`Class.method`), or the full path when
it moved to another module. Signatures may have changed where a function
became a method: the data it took as arguments is now the instance.

- `scmle.api.erasure.receipts.Receipt.to_dict` -> `Receipt.encode`
- `scmle.api.erasure.steps.Step.to_dict` -> `Step.encode`
- `scmle.api.non_tabular.Scope.to_dict` -> `Scope.encode`
- `scmle.artifacts.bundle.provenance.Manifest.to_dict` -> `Manifest.encode`
- `scmle.artifacts.claims_audit.verdict.Finding.to_dict` -> `Finding.encode`
- `scmle.artifacts.claims_audit.verdict.Verification.to_dict` -> `Verification.encode`
- `scmle.assurance.admissibility.attestations.Affidavit.from_dict` -> `Affidavit.decode`
- `scmle.assurance.admissibility.attestations.Affidavit.to_dict` -> `Affidavit.encode`
- `scmle.assurance.admissibility.dag.Dag.to_dict` -> `Dag.encode`
- `scmle.assurance.admissibility.leakage.assessment.Assessments.to_dict` -> `Assessments.encode`
- `scmle.assurance.admissibility.provenance.Attestation.from_dict` -> `Attestation.decode`
- `scmle.assurance.admissibility.provenance.Attestation.to_dict` -> `Attestation.encode`
- `scmle.assurance.admissibility.provenance.Dictionary.from_dict` -> `Dictionary.decode`
- `scmle.assurance.admissibility.provenance.Dictionary.to_dict` -> `Dictionary.encode`
- `scmle.assurance.admissibility.provenance.Lead.from_dict` -> `Lead.decode`
- `scmle.assurance.admissibility.provenance.Lead.to_dict` -> `Lead.encode`
- `scmle.assurance.admissibility.provenance.Pedigree.from_dict` -> `Pedigree.decode`
- `scmle.assurance.admissibility.provenance.Pedigree.to_dict` -> `Pedigree.encode`
- `scmle.assurance.admissibility.provenance.Reconstruction.from_dict` -> `Reconstruction.decode`
- `scmle.assurance.admissibility.provenance.Reconstruction.to_dict` -> `Reconstruction.encode`
- `scmle.assurance.admissibility.reconciliation.Explanation.from_dict` -> `Explanation.decode`
- `scmle.assurance.admissibility.reconciliation.Explanation.to_dict` -> `Explanation.encode`
- `scmle.assurance.admissibility.reconciliation.Reconciliation.to_dict` -> `Reconciliation.encode`
- `scmle.assurance.admissibility.reconciliation.Verdict.to_dict` -> `Verdict.encode`
- `scmle.assurance.admissibility.rules.Admissibility.to_dict` -> `Admissibility.encode`
- `scmle.assurance.admissibility.rules.Decision.from_dict` -> `Decision.decode`
- `scmle.assurance.admissibility.rules.Decision.to_dict` -> `Decision.encode`
- `scmle.assurance.admissibility.screen.report.Screen.to_dict` -> `Screen.encode`
- `scmle.assurance.charter.causal.Attestor.from_dict` -> `Attestor.decode`
- `scmle.assurance.charter.causal.Attestor.to_dict` -> `Attestor.encode`
- `scmle.assurance.charter.causal.Confounding.from_dict` -> `Confounding.decode`
- `scmle.assurance.charter.causal.Confounding.to_dict` -> `Confounding.encode`
- `scmle.assurance.charter.causal.Control.from_dict` -> `Control.decode`
- `scmle.assurance.charter.causal.Control.to_dict` -> `Control.encode`
- `scmle.assurance.charter.causal.Question.from_dict` -> `Question.decode`
- `scmle.assurance.charter.causal.Question.to_dict` -> `Question.encode`
- `scmle.assurance.charter.causal.Subgroup.from_dict` -> `Subgroup.decode`
- `scmle.assurance.charter.causal.Subgroup.to_dict` -> `Subgroup.encode`
- `scmle.assurance.charter.contracts.parts.Choice.from_dict` -> `Choice.decode`
- `scmle.assurance.charter.contracts.parts.Choice.to_dict` -> `Choice.encode`
- `scmle.assurance.charter.contracts.parts.Estimand.from_dict` -> `Estimand.decode`
- `scmle.assurance.charter.contracts.parts.Estimand.to_dict` -> `Estimand.encode`
- `scmle.assurance.charter.contracts.parts.Event.from_dict` -> `Event.decode`
- `scmle.assurance.charter.contracts.parts.Event.to_dict` -> `Event.encode`
- `scmle.assurance.charter.contracts.parts.Sizes.from_dict` -> `Sizes.decode`
- `scmle.assurance.charter.contracts.parts.Sizes.to_dict` -> `Sizes.encode`
- `scmle.assurance.charter.contracts.parts.Trigger.from_dict` -> `Trigger.decode`
- `scmle.assurance.charter.contracts.parts.Trigger.to_dict` -> `Trigger.encode`
- `scmle.assurance.charter.contracts.specification.Charter.from_dict` -> `Charter.decode`
- `scmle.assurance.charter.contracts.specification.Charter.to_dict` -> `Charter.encode`
- `scmle.assurance.charter.decision.Constraint.from_dict` -> `Constraint.decode`
- `scmle.assurance.charter.decision.Constraint.to_dict` -> `Constraint.encode`
- `scmle.assurance.charter.decision.Experiment.from_dict` -> `Experiment.decode`
- `scmle.assurance.charter.decision.Experiment.to_dict` -> `Experiment.encode`
- `scmle.assurance.charter.decision.Gates.from_dict` -> `Gates.decode`
- `scmle.assurance.charter.decision.Gates.to_dict` -> `Gates.encode`
- `scmle.assurance.charter.decision.Guardrail.from_dict` -> `Guardrail.decode`
- `scmle.assurance.charter.decision.Guardrail.to_dict` -> `Guardrail.encode`
- `scmle.assurance.charter.decision.Layer.from_dict` -> `Layer.decode`
- `scmle.assurance.charter.decision.Layer.to_dict` -> `Layer.encode`
- `scmle.assurance.charter.decision.Policy.from_dict` -> `Policy.decode`
- `scmle.assurance.charter.decision.Policy.to_dict` -> `Policy.encode`
- `scmle.assurance.charter.feasibility.Feasibility.from_dict` -> `Feasibility.decode`
- `scmle.assurance.charter.feasibility.Feasibility.to_dict` -> `Feasibility.encode`
- `scmle.assurance.charter.ingest.Attribute.from_dict` -> `Attribute.decode`
- `scmle.assurance.charter.ingest.Attribute.to_dict` -> `Attribute.encode`
- `scmle.assurance.charter.ingest.Entity.from_dict` -> `Entity.decode`
- `scmle.assurance.charter.ingest.Entity.to_dict` -> `Entity.encode`
- `scmle.assurance.charter.ingest.Expectation.from_dict` -> `Expectation.decode`
- `scmle.assurance.charter.ingest.Expectation.to_dict` -> `Expectation.encode`
- `scmle.assurance.charter.ingest.Ingestion.from_dict` -> `Ingestion.decode`
- `scmle.assurance.charter.ingest.Ingestion.to_dict` -> `Ingestion.encode`
- `scmle.assurance.charter.ingest.Pass.from_dict` -> `Pass.decode`
- `scmle.assurance.charter.ingest.Pass.to_dict` -> `Pass.encode`
- `scmle.assurance.charter.ingest.Total.from_dict` -> `Total.decode`
- `scmle.assurance.charter.ingest.Total.to_dict` -> `Total.encode`
- `scmle.assurance.charter.ingest.Totals.from_dict` -> `Totals.decode`
- `scmle.assurance.charter.ingest.Totals.to_dict` -> `Totals.encode`
- `scmle.assurance.charter.rules.Procedure.from_dict` -> `Procedure.decode`
- `scmle.assurance.charter.rules.Procedure.to_dict` -> `Procedure.encode`
- `scmle.assurance.charter.uncertainty.Uncertainty.from_dict` -> `Uncertainty.decode`
- `scmle.assurance.charter.uncertainty.Uncertainty.to_dict` -> `Uncertainty.encode`
- `scmle.assurance.coverage_slices.Gate.to_dict` -> `Gate.encode`
- `scmle.assurance.custody.manifest.Manifest.from_dict` -> `Manifest.decode`
- `scmle.assurance.custody.manifest.Manifest.to_dict` -> `Manifest.encode`
- `scmle.assurance.detectors.certificates.Certification.from_dict` -> `Certification.decode`
- `scmle.assurance.detectors.certificates.Certification.to_dict` -> `Certification.encode`
- `scmle.assurance.detectors.certificates.Outcome.from_dict` -> `Outcome.decode`
- `scmle.assurance.detectors.certificates.Outcome.to_dict` -> `Outcome.encode`
- `scmle.assurance.detectors.certificates.Standard.from_dict` -> `Standard.decode`
- `scmle.assurance.detectors.certificates.Standard.to_dict` -> `Standard.encode`
- `scmle.assurance.detectors.certificates.Store.from_dict` -> `Store.decode`
- `scmle.assurance.detectors.certificates.Store.to_dict` -> `Store.encode`
- `scmle.assurance.detectors.duplicates.Duplicates.to_dict` -> `Duplicates.encode`
- `scmle.assurance.detectors.labels.Noise.to_dict` -> `Noise.encode`
- `scmle.assurance.detectors.missingness.Missingness.to_dict` -> `Missingness.encode`
- `scmle.assurance.detectors.sentinels.Sentinels.to_dict` -> `Sentinels.encode`
- `scmle.assurance.framing.baseline.Outcome.to_dict` -> `Outcome.encode`
- `scmle.assurance.framing.baseline.Selectivity.to_dict` -> `Selectivity.encode`
- `scmle.assurance.framing.costs.Tariff.from_dict` -> `Tariff.decode`
- `scmle.assurance.framing.costs.Tariff.to_dict` -> `Tariff.encode`
- `scmle.assurance.framing.draft.records.Draft.to_dict` -> `Draft.encode`
- `scmle.assurance.framing.draft.records.Offer.from_dict` -> `Offer.decode`
- `scmle.assurance.framing.draft.records.Probe.to_dict` -> `Probe.encode`
- `scmle.assurance.framing.feasibility.Verdict.to_dict` -> `Verdict.encode`
- `scmle.assurance.framing.questions.Question.to_dict` -> `Question.encode`
- `scmle.assurance.framing.refusal.Calibration.to_dict` -> `Calibration.encode`
- `scmle.assurance.ingest.budget.Budget.to_dict` -> `Budget.encode`
- `scmle.assurance.ingest.budget.Meter.to_dict` -> `Meter.encode`
- `scmle.assurance.ingest.budget.Stop.to_dict` -> `Stop.encode`
- `scmle.assurance.ingest.entities.resolution.Resolution.to_dict` -> `Resolution.encode`
- `scmle.assurance.ingest.entities.sampling.Band.to_dict` -> `Band.encode`
- `scmle.assurance.ingest.entities.sampling.Estimate.to_dict` -> `Estimate.encode`
- `scmle.assurance.ingest.grain.Candidate.to_dict` -> `Candidate.encode`
- `scmle.assurance.ingest.grain.Scan.to_dict` -> `Scan.encode`
- `scmle.assurance.ingest.grain.Verdict.to_dict` -> `Verdict.encode`
- `scmle.assurance.ingest.joins.Joins.to_dict` -> `Joins.encode`
- `scmle.assurance.ingest.joins.Link.to_dict` -> `Link.encode`
- `scmle.assurance.ingest.profile.Aggregates.to_dict` -> `Aggregates.encode`
- `scmle.assurance.ingest.profile.Catalog.to_dict` -> `Catalog.encode`
- `scmle.assurance.ingest.profile.Census.to_dict` -> `Census.encode`
- `scmle.assurance.ingest.reconcile.Report.to_dict` -> `Report.encode`
- `scmle.assurance.ingest.synthesize.selection.Selection.to_dict` -> `Selection.encode`
- `scmle.assurance.ledger.budget.Alpha.from_dict` -> `Alpha.decode`
- `scmle.assurance.ledger.budget.Alpha.to_dict` -> `Alpha.encode`
- `scmle.assurance.ledger.budget.Decision.from_dict` -> `Decision.decode`
- `scmle.assurance.ledger.budget.Decision.to_dict` -> `Decision.encode`
- `scmle.assurance.ledger.budget.Tolerance.from_dict` -> `Tolerance.decode`
- `scmle.assurance.ledger.budget.Tolerance.to_dict` -> `Tolerance.encode`
- `scmle.assurance.ledger.confirm.records.Confirmation.to_dict` -> `Confirmation.encode`
- `scmle.assurance.ledger.confirm.thresholdout.Answer.to_dict` -> `Answer.encode`
- `scmle.assurance.ledger.confirm.thresholdout.Terms.from_dict` -> `Terms.decode`
- `scmle.assurance.ledger.confirm.thresholdout.Terms.to_dict` -> `Terms.encode`
- `scmle.assurance.ledger.controls.Control.from_dict` -> `Control.decode`
- `scmle.assurance.ledger.controls.Control.to_dict` -> `Control.encode`
- `scmle.assurance.ledger.ledger.records.Test.from_dict` -> `Test.decode`
- `scmle.assurance.ledger.ledger.records.Test.to_dict` -> `Test.encode`
- `scmle.assurance.ledger.online_fdr.settings.Settings.from_dict` -> `Settings.decode`
- `scmle.assurance.ledger.online_fdr.settings.Settings.to_dict` -> `Settings.encode`
- `scmle.assurance.robustness.coverage.Cell.to_dict` -> `Cell.encode`
- `scmle.assurance.robustness.forward.Finding.to_dict` -> `Finding.encode`
- `scmle.assurance.robustness.forward.Forward.to_dict` -> `Forward.encode`
- `scmle.assurance.robustness.multiverse.Specification.to_dict` -> `Specification.encode`
- `scmle.assurance.robustness.periods.Periods.to_dict` -> `Periods.encode`
- `scmle.assurance.robustness.shift.Drift.to_dict` -> `Drift.encode`
- `scmle.assurance.robustness.shift.Shift.to_dict` -> `Shift.encode`
- `scmle.assurance.robustness.stability.assessment.Stability.to_dict` -> `Stability.encode`
- `scmle.assurance.robustness.stability.estimation.Thresholds.to_dict` -> `Thresholds.encode`
- `scmle.assurance.robustness.stability.estimation.Variant.to_dict` -> `Variant.encode`
- `scmle.assurance.robustness.stability.permutation.Curve.to_dict` -> `Curve.encode`
- `scmle.causal.identification.aipw.Difference.to_dict` -> `Difference.encode`
- `scmle.causal.identification.aipw.Estimate.to_dict` -> `Estimate.encode`
- `scmle.causal.identification.attest.Applied.to_dict` -> `Applied.encode`
- `scmle.causal.identification.attest.Attestation.from_dict` -> `Attestation.decode`
- `scmle.causal.identification.attest.Attestation.to_dict` -> `Attestation.encode`
- `scmle.causal.identification.battery.Battery.to_dict` -> `Battery.encode`
- `scmle.causal.identification.battery.Replication.to_dict` -> `Replication.encode`
- `scmle.causal.identification.battery.Test.to_dict` -> `Test.encode`
- `scmle.causal.identification.certified.Gate.to_dict` -> `Gate.encode`
- `scmle.causal.identification.did.Estimate.to_dict` -> `Estimate.encode`
- `scmle.causal.identification.iv.Estimate.to_dict` -> `Estimate.encode`
- `scmle.causal.identification.rd.Estimate.to_dict` -> `Estimate.encode`
- `scmle.causal.identification.select.Plan.to_dict` -> `Plan.encode`
- `scmle.causal.identification.select.Verdict.to_dict` -> `Verdict.encode`
- `scmle.causal.identification.sensitivity.Sensitivity.to_dict` -> `Sensitivity.encode`
- `scmle.causal.identification.synth.Estimate.to_dict` -> `Estimate.encode`
- `scmle.causal.identification.tier.Assignment.to_dict` -> `Assignment.encode`
- `scmle.contracts.artifacts.Interface.from_dict` -> `Interface.decode`
- `scmle.contracts.artifacts.Interface.to_dict` -> `Interface.encode`
- `scmle.contracts.artifacts.conceal` -> `Cloak.conceal`
- `scmle.contracts.artifacts.derive` -> `Cloak.derive`
- `scmle.contracts.artifacts.token` -> `Cloak.token`
- `scmle.contracts.capabilities.declarations.Capability.to_dict` -> `Capability.encode`
- `scmle.contracts.capabilities.declarations.Coordinate.to_dict` -> `Coordinate.encode`
- `scmle.contracts.capabilities.declarations.Declaration.to_dict` -> `Declaration.encode`
- `scmle.contracts.capabilities.declarations.Reason.to_dict` -> `Reason.encode`
- `scmle.contracts.capabilities.declarations.Resources.to_dict` -> `Resources.encode`
- `scmle.contracts.capabilities.registry.Registry.to_dict` -> `Registry.encode`
- `scmle.contracts.capabilities.registry.Registry.to_json` -> `Registry.encode`
- `scmle.contracts.data.findings.Finding.from_dict` -> `Finding.decode`
- `scmle.contracts.data.findings.Finding.to_dict` -> `Finding.encode`
- `scmle.contracts.data.findings.normalise` -> `Observation.normalise`
- `scmle.contracts.data.findings.vet` -> `Finding.vet`
- `scmle.contracts.data.profiles.Blueprint.to_dict` -> `Blueprint.encode`
- `scmle.contracts.data.profiles.Curation.to_dict` -> `Curation.encode`
- `scmle.contracts.data.profiles.Datasheet.to_dict` -> `Datasheet.encode`
- `scmle.contracts.data.profiles.Portrait.to_dict` -> `Portrait.encode`
- `scmle.contracts.data.provenance.Ancestry.from_dict` -> `Ancestry.decode`
- `scmle.contracts.data.provenance.Ancestry.to_dict` -> `Ancestry.encode`
- `scmle.contracts.data.provenance.Confidentiality.from_dict` -> `Confidentiality.decode`
- `scmle.contracts.data.provenance.Confidentiality.to_dict` -> `Confidentiality.encode`
- `scmle.contracts.data.provenance.Manifest.from_dict` -> `Manifest.decode`
- `scmle.contracts.data.provenance.Manifest.to_dict` -> `Manifest.encode`
- `scmle.contracts.data.provenance.Origin.from_dict` -> `Origin.decode`
- `scmle.contracts.data.provenance.Origin.to_dict` -> `Origin.encode`
- `scmle.contracts.data.provenance.Passport.from_dict` -> `Passport.decode`
- `scmle.contracts.data.provenance.Passport.to_dict` -> `Passport.encode`
- `scmle.contracts.errors.Failure.dump` -> `Failure.encode`
- `scmle.contracts.evaluation.parts.confine` -> `Canonical.fraction`
- `scmle.contracts.evaluation.parts.qualify` -> `Explanations.qualify`
- `scmle.contracts.evaluation.parts.vet` -> `Canonical.distinct`
- `scmle.contracts.evaluation.policy.Registry.to_dict` -> `Registry.encode`
- `scmle.contracts.events.Event.to_json` -> `Event.encode`
- `scmle.contracts.events.stamp` -> `Event.stamp`
- `scmle.contracts.evidence.Index.from_dict` -> `Index.decode`
- `scmle.contracts.evidence.Index.to_dict` -> `Index.encode`
- `scmle.contracts.evidence.Record.from_dict` -> `Record.decode`
- `scmle.contracts.evidence.Record.to_dict` -> `Record.encode`
- `scmle.contracts.experiments.Decision.to_dict` -> `Decision.encode`
- `scmle.contracts.experiments.Plan.from_dict` -> `Plan.decode`
- `scmle.contracts.experiments.Plan.to_dict` -> `Plan.encode`
- `scmle.contracts.experiments.Trial.to_dict` -> `Trial.encode`
- `scmle.contracts.explanations.Evidence.anchor` -> `Evidence.instant`
- `scmle.contracts.lineage.Edge.from_dict` -> `Edge.decode`
- `scmle.contracts.lineage.Edge.to_dict` -> `Edge.encode`
- `scmle.contracts.lineage.Graph.from_dict` -> `Graph.decode`
- `scmle.contracts.lineage.Graph.to_dict` -> `Graph.encode`
- `scmle.contracts.lineage.Node.from_dict` -> `Node.decode`
- `scmle.contracts.lineage.Node.to_dict` -> `Node.encode`
- `scmle.contracts.modalities.Declaration.to_dict` -> `Declaration.encode`
- `scmle.contracts.modalities.Proof.to_dict` -> `Proof.encode`
- `scmle.contracts.modalities.Registry.to_dict` -> `Registry.encode`
- `scmle.contracts.modalities.Registry.to_json` -> `Registry.encode`
- `scmle.contracts.modalities.restore` -> `Bespoke.restore`
- `scmle.contracts.modalities.serialise` -> `Bespoke.serialise`
- `scmle.contracts.observability.Inference.to_dict` -> `Inference.encode`
- `scmle.contracts.observability.Requirements.to_dict` -> `Requirements.encode`
- `scmle.contracts.observability.Sample.from_dict` -> `Sample.decode`
- `scmle.contracts.observability.Sample.to_dict` -> `Sample.encode`
- `scmle.contracts.observability.canonize` -> `Requirements.canonize`
- `scmle.contracts.observability.validate` -> `scmle.contracts.qualification.Field.instant`
- `scmle.contracts.performance.Baseline.to_dict` -> `Baseline.encode`
- `scmle.contracts.performance.Budget.to_dict` -> `Budget.encode`
- `scmle.contracts.performance.Comparison.to_dict` -> `Comparison.encode`
- `scmle.contracts.performance.Observation.from_dict` -> `Observation.decode`
- `scmle.contracts.performance.Observation.to_dict` -> `Observation.encode`
- `scmle.contracts.performance.Run.from_dict` -> `Run.decode`
- `scmle.contracts.performance.Run.to_dict` -> `Run.encode`
- `scmle.contracts.performance.Verdict.to_dict` -> `Verdict.encode`
- `scmle.contracts.performance.parse` -> `scmle.contracts.qualification.Field.moment`
- `scmle.contracts.performance.rise` -> `Baseline.rise`
- `scmle.contracts.performance.weigh` -> `Baseline.weigh`
- `scmle.contracts.qualification.Certificate.from_dict` -> `Certificate.decode`
- `scmle.contracts.qualification.Certificate.to_dict` -> `Certificate.encode`
- `scmle.contracts.qualification.Check.from_dict` -> `Check.decode`
- `scmle.contracts.qualification.Check.to_dict` -> `Check.encode`
- `scmle.contracts.qualification.Claim.from_dict` -> `Claim.decode`
- `scmle.contracts.qualification.Claim.to_dict` -> `Claim.encode`
- `scmle.contracts.qualification.count` -> `Field.count`
- `scmle.contracts.qualification.finite` -> `Field.finite`
- `scmle.contracts.qualification.probability` -> `Field.probability`
- `scmle.contracts.qualification.tupled` -> `Field.tupled`
- `scmle.contracts.records.Record.detect` -> `History.detect`
- `scmle.contracts.records.anchor` -> `Record.anchor`
- `scmle.contracts.records.detect` -> `History.detect`
- `scmle.contracts.records.gather` -> `Nested.gather`
- `scmle.contracts.records.load` -> `History.load`
- `scmle.contracts.records.scatter` -> `Nested.scatter`
- `scmle.contracts.records.shift` -> `Nested.shift`
- `scmle.contracts.reliability.Evidence.from_dict` -> `Evidence.decode`
- `scmle.contracts.reliability.Evidence.to_dict` -> `Evidence.encode`
- `scmle.contracts.reliability.Plan.from_dict` -> `Plan.decode`
- `scmle.contracts.reliability.Plan.to_dict` -> `Plan.encode`
- `scmle.contracts.reliability.Registry.from_dict` -> `Registry.decode`
- `scmle.contracts.reliability.Registry.to_dict` -> `Registry.encode`
- `scmle.contracts.reliability.Registry.to_json` -> `Registry.encode`
- `scmle.contracts.reliability.drills` -> `Plan.drills`
- `scmle.contracts.reliability.require` -> `Plan.require`
- `scmle.contracts.serving.digest` -> `Inquiry.digest`
- `scmle.contracts.serving.parse` -> `Inquiry.parse`
- `scmle.contracts.signing.canonicalise` -> `Signer.canonicalise`
- `scmle.contracts.signing.keying` -> `Signer.keying`
- `scmle.contracts.signing.lookup` -> `Signer.lookup`
- `scmle.contracts.signing.mac` -> `Signer.mac`
- `scmle.contracts.tasks.config.exclusive` -> `Config.exclusive`
- `scmle.contracts.tasks.config.ordered` -> `Config.ordered`
- `scmle.contracts.tasks.config.parts` -> `Config.parts`
- `scmle.contracts.tasks.config.renamed` -> `Config.renamed`
- `scmle.contracts.tasks.config.streamed` -> `Config.streamed`
- `scmle.contracts.tasks.config.targeted` -> `Config.targeted`
- `scmle.contracts.tasks.config.validate` -> `Config.partitioned`
- `scmle.contracts.tasks.graph.derive` -> `Node.derive`
- `scmle.contracts.tasks.graph.featurize` -> `Node.featurize`
- `scmle.contracts.tasks.graph.horizons` -> `scmle.contracts.tasks.config.Config.horizons`
- `scmle.contracts.tasks.sections.normalize` -> `Section.normalize`
- `scmle.contracts.tasks.sections.spell` -> `Vocabulary.spell`
- `scmle.contracts.tasks.sections.succeed` -> `Vocabulary.keys`
- `scmle.contracts.tasks.sections.warn` -> removed (an old name is refused, not read with a warning)
- `scmle.data.catalog.canon.canonicalize` -> `Canon.canonicalize`
- `scmle.data.catalog.canon.canonize` -> `Canon.canonize`
- `scmle.data.catalog.canon.convert` -> `Canon.convert`
- `scmle.data.catalog.canon.fingerprint` -> `Canon.fingerprint`
- `scmle.data.catalog.canon.normalise` -> `Canon.normalise`
- `scmle.data.catalog.evidence.Duplication.from_dict` -> `Duplication.decode`
- `scmle.data.catalog.evidence.Duplication.to_dict` -> `Duplication.encode`
- `scmle.data.catalog.evidence.Field.from_dict` -> `Field.decode`
- `scmle.data.catalog.evidence.Field.to_dict` -> `Field.encode`
- `scmle.data.catalog.evidence.Labeling.from_dict` -> `Labeling.decode`
- `scmle.data.catalog.evidence.Labeling.to_dict` -> `Labeling.encode`
- `scmle.data.catalog.evidence.Missingness.from_dict` -> `Missingness.decode`
- `scmle.data.catalog.evidence.Missingness.to_dict` -> `Missingness.encode`
- `scmle.data.catalog.identity.Source.from_dict` -> `Source.decode`
- `scmle.data.catalog.identity.Source.to_dict` -> `Source.encode`
- `scmle.data.catalog.identity.assay` -> `Digest.assay`
- `scmle.data.catalog.identity.normalize` -> `Source.normalize`
- `scmle.data.catalog.inspection.adopt` -> `Intake.adopt`
- `scmle.data.catalog.inspection.assemble` -> `Intake.assemble`
- `scmle.data.catalog.inspection.coerce` -> `Intake.coerce`
- `scmle.data.catalog.inspection.dedupe` -> `Frame.dedupe`
- `scmle.data.catalog.inspection.describe` -> `Frame.describe`
- `scmle.data.catalog.inspection.examine` -> `Observation.examine`
- `scmle.data.catalog.inspection.extract` -> `Frame.extract`
- `scmle.data.catalog.inspection.fallback` -> `Intake.fallback`
- `scmle.data.catalog.inspection.measure` -> `Frame.measure`
- `scmle.data.catalog.inspection.scrutinize` -> `Observation.scrutinize`
- `scmle.data.catalog.inspection.sequential` -> `Intake.sequential`
- `scmle.data.catalog.inspection.summarize` -> `Frame.summarize`
- `scmle.data.catalog.inspection.tabulate` -> `Intake.tabulate`
- `scmle.data.catalog.inspection.tally` -> `Frame.tally`
- `scmle.data.catalog.inspection.weigh` -> `Observation.weigh`
- `scmle.data.catalog.manifest.Catalog.from_dict` -> `Catalog.decode`
- `scmle.data.catalog.manifest.Catalog.to_dict` -> `Catalog.encode`
- `scmle.data.catalog.manifest.adopt` -> `scmle.data.catalog.identity.Source.adopt`
- `scmle.data.catalog.manifest.census` -> `Catalog.census`
- `scmle.data.catalog.manifest.fingerprint` -> `Catalog.fingerprint`
- `scmle.data.catalog.manifest.lift` -> `Parts.lift`
- `scmle.data.catalog.manifest.load` -> `Catalog.load`
- `scmle.data.catalog.manifest.lower` -> `Parts.lower`
- `scmle.data.catalog.manifest.vet` -> `Catalog.vet`
- `scmle.data.catalog.manifest.withhold` -> `scmle.data.catalog.identity.Source.withhold`
- `scmle.data.modalities.audio.metadata.Transcript.to_dict` -> `Transcript.encode`
- `scmle.data.modalities.audio.sample.identify` -> `Sample.identify`
- `scmle.data.modalities.audio.spectrum.describe` -> `Trace.describe`
- `scmle.data.modalities.audio.spectrum.envelope` -> `Tally.envelope`
- `scmle.data.modalities.audio.spectrum.masks` -> `Tally.masks`
- `scmle.data.modalities.audio.spectrum.reader` -> `Container.open`
- `scmle.data.modalities.audio.survey.confidence` -> `Survey.confidence`
- `scmle.data.modalities.audio.survey.drift` -> `Survey.drift`
- `scmle.data.modalities.audio.survey.risks` -> `Survey.risks`
- `scmle.data.modalities.audio.survey.transcription` -> `Survey.transcription`
- `scmle.data.modalities.audio.wav.encode` -> `Wav.encode`
- `scmle.data.modalities.audio.wav.extract` -> `Wav.extract`
- `scmle.data.modalities.audio.wav.parse` -> `Wav.parse`
- `scmle.data.modalities.audio.wav.pcm` -> `Wav.pcm`
- `scmle.data.modalities.audio.wav.scaled` -> `Width.decode`
- `scmle.data.modalities.audio.wav.statistics` -> `Wav.statistics`
- `scmle.data.modalities.cohorts.bucket` -> `scmle.data.modalities.curation.Curation.bucket`
- `scmle.data.modalities.cohorts.consensus` -> `Cohorts.consensus`
- `scmle.data.modalities.cohorts.divide` -> `Cohorts.divide`
- `scmle.data.modalities.curation.Curation.to_dict` -> `Curation.encode`
- `scmle.data.modalities.curation.Datasheet.to_dict` -> `Datasheet.encode`
- `scmle.data.modalities.curation.allocate` -> `Holdout.allocate`
- `scmle.data.modalities.curation.audit` -> `Datasheet.audit`
- `scmle.data.modalities.curation.conflict` -> `Curation.conflict`
- `scmle.data.modalities.curation.digest` -> `Curation.digest`
- `scmle.data.modalities.curation.disclose` -> `Datasheet.disclose`
- `scmle.data.modalities.curation.findings` -> `Datasheet.findings`
- `scmle.data.modalities.curation.flaw` -> `Curation.flaw`
- `scmle.data.modalities.curation.govern` -> `Datasheet.govern`
- `scmle.data.modalities.curation.identify` -> `Datasheet.identify`
- `scmle.data.modalities.curation.proofread` -> `Datasheet.proofread`
- `scmle.data.modalities.curation.roundtrip` -> `Datasheet.roundtrip`
- `scmle.data.modalities.curation.stratify` -> `Holdout.stratify`
- `scmle.data.modalities.curation.tally` -> `Curation.tally`
- `scmle.data.modalities.document.elements.Citation.to_dict` -> `Citation.encode`
- `scmle.data.modalities.document.elements.Layout.to_dict` -> `Layout.encode`
- `scmle.data.modalities.document.elements.pii` -> `scmle.data.modalities.document.text.Text.pii`
- `scmle.data.modalities.document.likeness.merge` -> `Forest.merge`
- `scmle.data.modalities.document.likeness.resemblance` -> `Resemblance.jaccard`
- `scmle.data.modalities.document.likeness.shingle` -> `Resemblance.shingle`
- `scmle.data.modalities.document.reader.slurp` -> `Reader.slurp`
- `scmle.data.modalities.document.report.Curation.to_dict` -> `Curation.encode`
- `scmle.data.modalities.document.review.flaw` -> `Review.flaw`
- `scmle.data.modalities.document.review.layering` -> `Review.layering`
- `scmle.data.modalities.document.review.legibility` -> `Review.legibility`
- `scmle.data.modalities.document.review.traceability` -> `Review.traceability`
- `scmle.data.modalities.document.text.detect` -> `Text.language`
- `scmle.data.modalities.document.text.segment` -> `Text.spans`
- `scmle.data.modalities.geospatial.blocks.design` -> `Blocks.design`
- `scmle.data.modalities.geospatial.blocks.encode` -> `Variogram.columns`
- `scmle.data.modalities.geospatial.blocks.label` -> `Blocks.label`
- `scmle.data.modalities.geospatial.blocks.reach` -> `Variogram.level`
- `scmle.data.modalities.geospatial.blocks.shrink` -> `Blocks.shrink`
- `scmle.data.modalities.geospatial.blocks.snap` -> `Blocks.snap`
- `scmle.data.modalities.geospatial.blocks.variogram` -> `Variogram.estimate`
- `scmle.data.modalities.geospatial.dataset.Reprojection.to_dict` -> `Reprojection.encode`
- `scmle.data.modalities.geospatial.evidence.Autocorrelation.to_dict` -> `Autocorrelation.encode`
- `scmle.data.modalities.geospatial.evidence.Join.to_dict` -> `Join.encode`
- `scmle.data.modalities.geospatial.evidence.Leakage.to_dict` -> `Leakage.encode`
- `scmle.data.modalities.geospatial.evidence.Match.to_dict` -> `Match.encode`
- `scmle.data.modalities.geospatial.evidence.Profile.to_dict` -> `Profile.encode`
- `scmle.data.modalities.geospatial.evidence.Provenance.to_dict` -> `Provenance.encode`
- `scmle.data.modalities.geospatial.geometry.autocorrelate` -> `scmle.data.modalities.geospatial.topology.Topology.moran`
- `scmle.data.modalities.geospatial.geometry.flatten` -> `Geometry.flatten`
- `scmle.data.modalities.geospatial.geometry.identify` -> `Placemark.identify`
- `scmle.data.modalities.geospatial.geometry.placemarks` -> `Placemark.parse`
- `scmle.data.modalities.geospatial.geometry.substitute` -> `Geometry.substitute`
- `scmle.data.modalities.geospatial.geometry.timestamp` -> `Placemark.timestamp`
- `scmle.data.modalities.geospatial.geometry.verify` -> `Placemark.verify`
- `scmle.data.modalities.geospatial.linkage.pairs` -> `Matcher.pairs`
- `scmle.data.modalities.geospatial.linkage.probe` -> `Matcher.probe`
- `scmle.data.modalities.geospatial.linkage.transform` -> `Projection.transform`
- `scmle.data.modalities.geospatial.raster.conform` -> `Tile.conform`
- `scmle.data.modalities.geospatial.raster.describe` -> `Picture.describe`
- `scmle.data.modalities.geospatial.raster.opener` -> `Raster.open`
- `scmle.data.modalities.geospatial.raster.thumbnail` -> `Scan.thumbnail`
- `scmle.data.modalities.geospatial.survey.findings` -> `Survey.findings`
- `scmle.data.modalities.geospatial.survey.timeline` -> `Survey.timeline`
- `scmle.data.modalities.geospatial.tables.declared` -> `Layer.declared`
- `scmle.data.modalities.geospatial.tables.dtype` -> `Layer.dtype`
- `scmle.data.modalities.geospatial.tables.foreign` -> `Layer.foreign`
- `scmle.data.modalities.geospatial.tables.load` -> `Layer.load`
- `scmle.data.modalities.geospatial.tables.planar` -> `scmle.data.modalities.geospatial.geometry.Geometry.planar`
- `scmle.data.modalities.geospatial.tables.scalar` -> `Layer.scalar`
- `scmle.data.modalities.geospatial.tables.shoelace` -> `scmle.data.modalities.geospatial.geometry.Geometry.shoelace`
- `scmle.data.modalities.geospatial.tables.tabulate` -> `Layer.tabulate`
- `scmle.data.modalities.geospatial.topology.permute` -> `Topology.permute`
- `scmle.data.modalities.graph.elements.Issue.to_dict` -> `Issue.encode`
- `scmle.data.modalities.graph.elements.Validation.to_dict` -> `Validation.encode`
- `scmle.data.modalities.graph.elements.normalize` -> `Edge.normalize`
- `scmle.data.modalities.graph.evidence.Connectivity.to_dict` -> `Connectivity.encode`
- `scmle.data.modalities.graph.evidence.Degrees.to_dict` -> `Degrees.encode`
- `scmle.data.modalities.graph.evidence.Profile.to_dict` -> `Profile.encode`
- `scmle.data.modalities.graph.files.edgelist` -> `Edgelist.read`
- `scmle.data.modalities.graph.files.lines` -> `Edgelist.lines`
- `scmle.data.modalities.graph.files.link` -> `Edgelist.link`
- `scmle.data.modalities.graph.preparation.apportion` -> `Preparation.apportion`
- `scmle.data.modalities.graph.preparation.arrange` -> `Preparation.arrange`
- `scmle.data.modalities.graph.preparation.chronicle` -> `Preparation.chronicle`
- `scmle.data.modalities.graph.preparation.debut` -> `Preparation.debut`
- `scmle.data.modalities.graph.preparation.featurize` -> `Preparation.featurize`
- `scmle.data.modalities.graph.preparation.induct` -> `Preparation.induct`
- `scmle.data.modalities.graph.preparation.prepare` -> `Preparation.prepare`
- `scmle.data.modalities.graph.preparation.valence` -> `Preparation.valence`
- `scmle.data.modalities.graph.survey.findings` -> `Survey.findings`
- `scmle.data.modalities.graph.survey.timeline` -> `Survey.timeline`
- `scmle.data.modalities.image.descriptor.describe` -> `Descriptor.describe`
- `scmle.data.modalities.image.descriptor.names` -> `Descriptor.names`
- `scmle.data.modalities.image.duplicates.islands` -> `Duplicates.islands`
- `scmle.data.modalities.image.evidence.Profile.to_dict` -> `Profile.encode`
- `scmle.data.modalities.image.linkage.edges` -> `Linkage.edges`
- `scmle.data.modalities.image.linkage.flat` -> `Linkage.flat`
- `scmle.data.modalities.image.linkage.signatures` -> `Linkage.signatures`
- `scmle.data.modalities.image.linkage.tail` -> `Linkage.tail`
- `scmle.data.modalities.image.linkage.thumbnails` -> `Linkage.thumbnails`
- `scmle.data.modalities.image.pixels.configure` -> `Pixels.configure`
- `scmle.data.modalities.image.sample.Augmentation.to_dict` -> `Augmentation.encode`
- `scmle.data.modalities.image.sample.Sample.to_dict` -> `Sample.encode`
- `scmle.data.modalities.image.sample.bounds` -> `Sample.bounds`
- `scmle.data.modalities.image.sample.examine` -> `Sample.examine`
- `scmle.data.modalities.image.sample.identify` -> `Sample.identify`
- `scmle.data.modalities.image.sample.imprint` -> `Sample.imprint`
- `scmle.data.modalities.image.survey.augmentation` -> `Survey.augmentation`
- `scmle.data.modalities.image.survey.defects` -> `Survey.defects`
- `scmle.data.modalities.image.survey.hazards` -> `Survey.hazards`
- `scmle.data.modalities.image.survey.palette` -> `Survey.palette`
- `scmle.data.modalities.video.sample.identify` -> `Sample.identify`
- `scmle.data.modalities.video.sample.timestamp` -> `Sample.timestamp`
- `scmle.data.modalities.video.stream.describe` -> `Video.describe`
- `scmle.data.modalities.video.stream.fraction` -> `Video.fraction`
- `scmle.data.modalities.video.stream.frames` -> `Video.frames`
- `scmle.data.modalities.video.stream.names` -> `Video.names`
- `scmle.data.modalities.video.stream.probe` -> `Video.probe`
- `scmle.data.modalities.video.survey.drift` -> `Survey.drift`
- `scmle.data.modalities.video.survey.risks` -> `Survey.risks`
- `scmle.data.modalities.video.survey.synchronization` -> `Survey.synchronization`
- `scmle.data.modalities.video.survey.timeline` -> `Survey.timeline`
- `scmle.data.profiling.label_noise.Noise.to_dict` -> `Noise.encode`
- `scmle.data.profiling.label_noise.affordable` -> `Budget.affordable`
- `scmle.data.profiling.label_noise.contradict` -> `Noise.contradict`
- `scmle.data.profiling.label_noise.cost` -> `Budget.cost`
- `scmle.data.profiling.label_noise.inspect` -> `Check.inspect`
- `scmle.data.profiling.label_noise.plan` -> `Budget.plan`
- `scmle.data.profiling.label_noise.skip` -> `Check.skip`
- `scmle.data.profiling.label_noise.unevaluated` -> `Check.unevaluated`
- `scmle.data.profiling.label_noise.ways` -> `Budget.ways`
- `scmle.data.profiling.missingness.Finding.to_dict` -> `Finding.encode`
- `scmle.data.profiling.missingness.assess` -> `Missingness.assess`
- `scmle.data.profiling.missingness.chisquare` -> `Missingness.chisquare`
- `scmle.data.profiling.missingness.mannwhitney` -> `Missingness.mannwhitney`
- `scmle.data.profiling.purity.determinacy` -> `Purity.determinacy`
- `scmle.data.profiling.purity.stump` -> `Purity.stump`
- `scmle.data.profiling.representativeness.Representativeness.to_dict` -> `Representativeness.encode`
- `scmle.data.profiling.representativeness.assess` -> `Comparison.assess`
- `scmle.data.profiling.representativeness.contrast` -> `Gap.contrast`
- `scmle.data.profiling.representativeness.distinguish` -> `Representativeness.distinguish`
- `scmle.data.profiling.representativeness.withhold` -> `Comparison.withhold`
- `scmle.data.readers.connectors.bucket.unpack` -> `Bucket.unpack`
- `scmle.data.readers.connectors.database.feed` -> `Database.feed`
- `scmle.data.readers.connectors.database.readonly` -> `Database.readonly`
- `scmle.data.readers.connectors.database.release` -> `Database.release`
- `scmle.data.readers.connectors.failure.persevere` -> `Retries.persevere`
- `scmle.data.readers.connectors.locator.canonicalize` -> `Locator.canonicalize`
- `scmle.data.readers.connectors.locator.identify` -> `Locator.identify`
- `scmle.data.readers.connectors.stream.classify` -> `Stream.classify`
- `scmle.data.readers.connectors.stream.interpret` -> `Stream.interpret`
- `scmle.data.readers.delimited.check` -> `Delimited.check`
- `scmle.data.readers.delimited.decode` -> `Payload.decode`
- `scmle.data.readers.delimited.inflate` -> `Payload.inflate`
- `scmle.data.readers.delimited.parse` -> `Delimited.parse`
- `scmle.data.readers.delimited.plausible` -> `Payload.plausible`
- `scmle.data.readers.delimited.records` -> `Delimited.records`
- `scmle.data.readers.delimited.settle` -> `Delimited.settle`
- `scmle.data.readers.delimited.sniff` -> `Delimited.sniff`
- `scmle.data.readers.delimited.strict` -> `Payload.strict`
- `scmle.data.readers.incremental.evidence.Ack.to_dict` -> `Ack.encode`
- `scmle.data.readers.incremental.evidence.Acknowledgement.from_dict` -> `Acknowledgement.decode`
- `scmle.data.readers.incremental.evidence.Acknowledgement.to_dict` -> `Acknowledgement.encode`
- `scmle.data.readers.incremental.evidence.Consumption.to_dict` -> `Consumption.encode`
- `scmle.data.readers.incremental.evidence.Settlement.from_dict` -> `Settlement.decode`
- `scmle.data.readers.incremental.evidence.Settlement.to_dict` -> `Settlement.encode`
- `scmle.data.readers.incremental.store.publish` -> `Ledger.publish`
- `scmle.data.readers.incremental.timeline.Checkpoint.from_dict` -> `Checkpoint.decode`
- `scmle.data.readers.incremental.timeline.Checkpoint.to_dict` -> `Checkpoint.encode`
- `scmle.data.readers.incremental.timeline.Event.from_dict` -> `Event.decode`
- `scmle.data.readers.incremental.timeline.Event.to_dict` -> `Event.encode`
- `scmle.data.readers.incremental.timeline.forward` -> `Checkpoint.forward`
- `scmle.data.readers.incremental.timeline.horizon` -> `Checkpoint.horizon`
- `scmle.data.readers.incremental.timeline.parse` -> `Event.parse`
- `scmle.data.readers.interchange.frame` -> `Table.frame`
- `scmle.data.readers.registry.Compatibility.to_dict` -> `Compatibility.encode`
- `scmle.data.readers.registry.Observation.from_dict` -> `Observation.decode`
- `scmle.data.readers.registry.Observation.to_dict` -> `Observation.encode`
- `scmle.data.readers.registry.Sources.from_dict` -> `Sources.decode`
- `scmle.data.readers.registry.Sources.to_dict` -> `Sources.encode`
- `scmle.data.readers.registry.Sources.to_json` -> `Sources.encode`
- `scmle.data.readers.registry.diff` -> `Compatibility.diff`
- `scmle.data.readers.stream.detect` -> `Chunks.detect`
- `scmle.data.readers.stream.frames` -> `Chunks.frames`
- `scmle.data.readers.stream.opened` -> `Chunks.opened`
- `scmle.data.readers.stream.render` -> `Chunks.render`
- `scmle.data.readers.stream.split` -> `Chunks.split`
- `scmle.data.readers.streaming.archive.confine` -> `Archive.confine`
- `scmle.data.readers.streaming.feed.locate` -> `Feed.locate`
- `scmle.data.readers.streaming.feed.pick` -> `Feed.pick`
- `scmle.data.readers.streaming.journal.adjoin` -> `scmle.data.readers.streaming.transaction.Settlement.adjoin`
- `scmle.data.readers.streaming.journal.replay` -> `scmle.data.readers.streaming.transaction.Settlement.replay`
- `scmle.data.readers.streaming.journal.settle` -> `scmle.data.readers.streaming.transaction.Settlement.settle`
- `scmle.data.readers.streaming.progress.Checkpoint.from_dict` -> `Checkpoint.decode`
- `scmle.data.readers.streaming.progress.Checkpoint.to_dict` -> `Checkpoint.encode`
- `scmle.data.readers.streaming.progress.advance` -> `Checkpoint.advance`
- `scmle.data.readers.streaming.progress.assay` -> `Checkpoint.assay`
- `scmle.data.readers.streaming.progress.validate` -> `Checkpoint.parse`
- `scmle.data.readers.streaming.sampling.allot` -> `Sampler.allot`
- `scmle.data.readers.streaming.sampling.retain` -> `Sampler.retain`
- `scmle.data.readers.streaming.sampling.scramble` -> `Sampler.scramble`
- `scmle.data.readers.streaming.sampling.sweep` -> `Sampler.sweep`
- `scmle.data.readers.streaming.transaction.Acknowledgement.from_dict` -> `Acknowledgement.decode`
- `scmle.data.readers.streaming.transaction.Acknowledgement.to_dict` -> `Acknowledgement.encode`
- `scmle.data.readers.streaming.transaction.Commitment.from_dict` -> `Commitment.decode`
- `scmle.data.readers.streaming.transaction.Commitment.to_dict` -> `Commitment.encode`
- `scmle.data.readers.streaming.transaction.Settlement.from_dict` -> `Settlement.decode`
- `scmle.data.readers.streaming.transaction.Settlement.to_dict` -> `Settlement.encode`
- `scmle.data.readers.streaming.transaction.Voucher.from_dict` -> `Voucher.decode`
- `scmle.data.readers.streaming.transaction.Voucher.to_dict` -> `Voucher.encode`
- `scmle.data.readers.tabular.identify` -> `Snapshot.identify`
- `scmle.data.readers.tabular.sanitize` -> `Snapshot.sanitize`
- `scmle.data.reference.Baseline.from_dict` -> `Baseline.decode`
- `scmle.data.reference.Baseline.to_dict` -> `Baseline.encode`
- `scmle.data.reference.Deciles.to_dict` -> `Deciles.encode`
- `scmle.data.reference.Frequencies.to_dict` -> `Frequencies.encode`
- `scmle.data.reference.Reference.to_dict` -> `Reference.encode`
- `scmle.data.splitting.splitters.partitions.Manifest.to_dict` -> `Manifest.encode`
- `scmle.data.store.processing.Processing.to_dict` -> `Processing.encode`
- `scmle.data.store.quality.Assessment.to_dict` -> `Assessment.encode`
- `scmle.data.store.quality.Finding.to_dict` -> `Finding.encode`
- `scmle.data.store.snapshot.Record.to_dict` -> `Record.encode`
- `scmle.decision.constraints.satisfaction.Satisfaction.to_dict` -> `Satisfaction.encode`
- `scmle.decision.netbenefit.Benefit.to_dict` -> `Benefit.encode`
- `scmle.decision.ope.Estimate.to_dict` -> `Estimate.encode`
- `scmle.decision.rollout.Decision.to_dict` -> `Decision.encode`
- `scmle.decision.threshold.Thresholding.to_dict` -> `Thresholding.encode`
- `scmle.deploy.contract.deployment.Deployment.from_dict` -> `Deployment.decode`
- `scmle.deploy.contract.deployment.Deployment.to_dict` -> `Deployment.encode`
- `scmle.deploy.contract.deployment.Probes.from_dict` -> `Probes.decode`
- `scmle.deploy.contract.deployment.Probes.to_dict` -> `Probes.encode`
- `scmle.deploy.contract.deployment.Resources.from_dict` -> `Resources.decode`
- `scmle.deploy.contract.deployment.Resources.to_dict` -> `Resources.encode`
- `scmle.deploy.contract.deployment.canonize` -> `Deployment.canonize`
- `scmle.deploy.contract.deployment.harden` -> `Deployment.harden`
- `scmle.deploy.contract.deployment.nonsecret` -> `Deployment.nonsecret`
- `scmle.deploy.contract.references.Bundle.from_dict` -> `Bundle.decode`
- `scmle.deploy.contract.references.Bundle.to_dict` -> `Bundle.encode`
- `scmle.deploy.contract.references.Image.from_dict` -> `Image.decode`
- `scmle.deploy.contract.references.Image.to_dict` -> `Image.encode`
- `scmle.deploy.contract.references.Secret.from_dict` -> `Secret.decode`
- `scmle.deploy.contract.references.Secret.to_dict` -> `Secret.encode`
- `scmle.deploy.contract.runtime.audit` -> `Runtime.audit`
- `scmle.deploy.contract.runtime.diff` -> `Runtime.diff`
- `scmle.deploy.contract.runtime.divergences` -> `Runtime.divergences`
- `scmle.deploy.contract.runtime.mounts` -> `Runtime.mounts`
- `scmle.deploy.gate.Decision.to_dict` -> `Decision.encode`
- `scmle.deploy.livetests.Check.from_dict` -> `Check.decode`
- `scmle.deploy.livetests.Check.to_dict` -> `Check.encode`
- `scmle.deploy.observation.Observation.to_dict` -> `Observation.encode`
- `scmle.deploy.parity.Parity.to_dict` -> `Parity.encode`
- `scmle.deploy.record.Record.from_dict` -> `Record.decode`
- `scmle.deploy.record.Record.to_dict` -> `Record.encode`
- `scmle.deploy.release_state.status.Finding.to_dict` -> `Finding.encode`
- `scmle.deploy.release_state.status.Outcome.to_dict` -> `Outcome.encode`
- `scmle.deploy.release_state.status.Reconciliation.to_dict` -> `Reconciliation.encode`
- `scmle.durability.append` -> `Disk.append`
- `scmle.durability.flush` -> `Disk.flush`
- `scmle.durability.latch` -> `Disk.latch`
- `scmle.durability.swap` -> `Disk.swap`
- `scmle.durability.sync` -> `Disk.sync`
- `scmle.durability.write` -> `Disk.write`
- `scmle.envelope.admit` -> `Trust.admit`
- `scmle.envelope.check` -> `Manifest.check`
- `scmle.envelope.fetch` -> `Manifest.fetch`
- `scmle.envelope.mac` -> `Trust.mac`
- `scmle.envelope.read` -> `Envelope.read`
- `scmle.envelope.seal` -> `Envelope.seal`
- `scmle.envelope.sign` -> `Manifest.sign`
- `scmle.envelope.vouch` -> `Trust.vouch`
- `scmle.evaluation.bias_variance.Decomposition.to_dict` -> `Decomposition.encode`
- `scmle.evaluation.conformal.Calibrator.from_dict` -> `Calibrator.decode`
- `scmle.evaluation.conformal.Calibrator.to_dict` -> `Calibrator.encode`
- `scmle.evaluation.criteria.Criterion.to_dict` -> `Criterion.encode`
- `scmle.evaluation.envelope.Envelope.from_dict` -> `Envelope.decode`
- `scmle.evaluation.envelope.Envelope.to_dict` -> `Envelope.encode`
- `scmle.evaluation.fit_health.Health.to_dict` -> `Health.encode`
- `scmle.evaluation.learning_curve.Curve.to_dict` -> `Curve.encode`
- `scmle.evaluation.longitudinal.declaration.Config.to_dict` -> `Config.encode`
- `scmle.evaluation.longitudinal.declaration.Estimand.to_dict` -> `Estimand.encode`
- `scmle.evaluation.longitudinal.declaration.Period.to_dict` -> `Period.encode`
- `scmle.evaluation.longitudinal.report.Estimation.from_dict` -> `Estimation.decode`
- `scmle.evaluation.longitudinal.report.Estimation.to_dict` -> `Estimation.encode`
- `scmle.evaluation.mitigation.Mitigation.to_dict` -> `Mitigation.encode`
- `scmle.evaluation.nested.Scores.to_dict` -> `Scores.encode`
- `scmle.evaluation.parameter_estimation.config.Config.to_dict` -> `Config.encode`
- `scmle.evaluation.parameter_estimation.declaration.Estimand.to_dict` -> `Estimand.encode`
- `scmle.evaluation.parameter_estimation.declaration.Estimate.to_dict` -> `Estimate.encode`
- `scmle.evaluation.parameter_estimation.declaration.Prior.to_dict` -> `Prior.encode`
- `scmle.evaluation.parameter_estimation.report.Estimation.from_dict` -> `Estimation.decode`
- `scmle.evaluation.parameter_estimation.report.Estimation.to_dict` -> `Estimation.encode`
- `scmle.evaluation.release.finding.Finding.to_dict` -> `Finding.encode`
- `scmle.evaluation.release.finding.Tally.to_dict` -> `Tally.encode`
- `scmle.evaluation.release.verdict.Scorecard.to_dict` -> `Scorecard.encode`
- `scmle.evaluation.release.verdict.Verdict.to_dict` -> `Verdict.encode`
- `scmle.evaluation.resources.Usage.to_dict` -> `Usage.encode`
- `scmle.evaluation.sensitivity.Sensitivity.to_dict` -> `Sensitivity.encode`
- `scmle.evaluation.sensitivity.Spread.to_dict` -> `Spread.encode`
- `scmle.evaluation.sequential.declaration.Config.to_dict` -> `Config.encode`
- `scmle.evaluation.sequential.declaration.Estimand.to_dict` -> `Estimand.encode`
- `scmle.evaluation.sequential.report.Diagnostics.to_dict` -> `Diagnostics.encode`
- `scmle.evaluation.sequential.report.Estimate.to_dict` -> `Estimate.encode`
- `scmle.evaluation.sequential.report.Estimation.from_dict` -> `Estimation.decode`
- `scmle.evaluation.sequential.report.Estimation.to_dict` -> `Estimation.encode`
- `scmle.evaluation.uplift.Propensity.to_dict` -> `Propensity.encode`
- `scmle.explainability.quality.Comparison.to_dict` -> `Comparison.encode`
- `scmle.explainability.quality.Evaluation.to_dict` -> `Evaluation.encode`
- `scmle.explainability.quality.Suite.to_dict` -> `Suite.encode`
- `scmle.explainability.quality.Thresholds.to_dict` -> `Thresholds.encode`
- `scmle.explainability.quality.Truth.to_dict` -> `Truth.encode`
- `scmle.governance.attestation.Attestation.from_dict` -> `Attestation.decode`
- `scmle.governance.attestation.Attestation.to_dict` -> `Attestation.encode`
- `scmle.governance.deployment_ledger.grants.Attestation.from_dict` -> `Attestation.decode`
- `scmle.governance.deployment_ledger.grants.Attestation.to_dict` -> `Attestation.encode`
- `scmle.governance.deployment_ledger.grants.Envelope.from_dict` -> `Envelope.decode`
- `scmle.governance.deployment_ledger.grants.Envelope.to_dict` -> `Envelope.encode`
- `scmle.governance.escalation.Curve.to_dict` -> `Curve.encode`
- `scmle.governance.escalation.Threshold.to_dict` -> `Threshold.encode`
- `scmle.governance.keyring.Credential.from_dict` -> `Credential.decode`
- `scmle.governance.keyring.Credential.to_dict` -> `Credential.encode`
- `scmle.governance.keyring.Keyring.from_dict` -> `Keyring.decode`
- `scmle.governance.keyring.Keyring.to_dict` -> `Keyring.encode`
- `scmle.governance.keyring.Keyring.to_json` -> `Keyring.canonize`
- `scmle.governance.keyring.Wrapper.from_dict` -> `Wrapper.decode`
- `scmle.governance.keyring.Wrapper.to_dict` -> `Wrapper.encode`
- `scmle.governance.loop.terms.Preregistration.from_dict` -> `Preregistration.decode`
- `scmle.governance.loop.terms.Preregistration.to_dict` -> `Preregistration.encode`
- `scmle.governance.model_card.Card.to_dict` -> `Card.encode`
- `scmle.governance.registry.Sanction.to_dict` -> `Sanction.encode`
- `scmle.governance.review.Recomputation.from_dict` -> `Recomputation.decode`
- `scmle.governance.review.Recomputation.to_dict` -> `Recomputation.encode`
- `scmle.governance.review.Signoff.from_dict` -> `Signoff.decode`
- `scmle.governance.review.Signoff.to_dict` -> `Signoff.encode`
- `scmle.inference.evidence.Link.to_dict` -> `Link.encode`
- `scmle.models.deeplearning.contracts.Boundary.to_dict` -> `Boundary.encode`
- `scmle.models.deeplearning.contracts.Checkpoint.to_dict` -> `Checkpoint.encode`
- `scmle.models.deeplearning.contracts.Contract.to_dict` -> `Contract.encode`
- `scmle.models.deeplearning.contracts.Contribution.to_dict` -> `Contribution.encode`
- `scmle.models.deeplearning.contracts.Explainability.to_dict` -> `Explainability.encode`
- `scmle.models.documents.records.Config.to_dict` -> `Config.encode`
- `scmle.models.documents.records.Drift.to_dict` -> `Drift.encode`
- `scmle.models.documents.records.Evaluation.to_dict` -> `Evaluation.encode`
- `scmle.models.documents.records.Explanation.to_dict` -> `Explanation.encode`
- `scmle.models.documents.records.Package.to_dict` -> `Package.encode`
- `scmle.models.forecast.families.loss` -> `Smoothing.loss`
- `scmle.models.forecast.families.scale` -> `Boosted.scale`
- `scmle.models.images.records.Config.to_dict` -> `Config.encode`
- `scmle.models.images.records.Drift.to_dict` -> `Drift.encode`
- `scmle.models.images.records.Evaluation.to_dict` -> `Evaluation.encode`
- `scmle.models.images.records.Explanation.to_dict` -> `Explanation.encode`
- `scmle.models.images.records.Package.to_dict` -> `Package.encode`
- `scmle.models.multitarget.estimators.forest` -> `Ensemble.forest`
- `scmle.models.ranking.estimators.sizes` -> `Pairwise.sizes`
- `scmle.models.uplift.estimators.expected` -> `Learner.expected`
- `scmle.models.uplift.estimators.split` -> `Learner.split`
- `scmle.models.uplift.estimators.train` -> `Learner.train`
- `scmle.monitoring.abtest.Comparison.to_dict` -> `Comparison.encode`
- `scmle.monitoring.alerts.Alert.to_dict` -> `Alert.encode`
- `scmle.monitoring.alerts.Delivery.to_dict` -> `Delivery.encode`
- `scmle.monitoring.incidents.Incident.from_dict` -> `Incident.decode`
- `scmle.monitoring.incidents.Incident.to_dict` -> `Incident.encode`
- `scmle.monitoring.monitor.Assessment.to_dict` -> `Assessment.encode`
- `scmle.monitoring.observability.Evaluation.to_dict` -> `Evaluation.encode`
- `scmle.monitoring.sequential_tests.Betting.from_dict` -> `Betting.decode`
- `scmle.monitoring.sequential_tests.Betting.to_dict` -> `Betting.encode`
- `scmle.monitoring.sequential_tests.Comparison.from_dict` -> `Comparison.decode`
- `scmle.monitoring.sequential_tests.Comparison.to_dict` -> `Comparison.encode`
- `scmle.monitoring.sequential_tests.Mixture.from_dict` -> `Mixture.decode`
- `scmle.monitoring.sequential_tests.Mixture.to_dict` -> `Mixture.encode`
- `scmle.monitoring.sequential_tests.Tripwire.from_dict` -> `Tripwire.decode`
- `scmle.monitoring.sequential_tests.Tripwire.to_dict` -> `Tripwire.encode`
- `scmle.monitoring.slo.Assessment.to_dict` -> `Assessment.encode`
- `scmle.monitoring.slo.Slo.to_dict` -> `Slo.encode`
- `scmle.operations.classify.Classification.to_dict` -> `Classification.encode`
- `scmle.operations.continuous.evaluation.Replacement.to_dict` -> `Replacement.encode`
- `scmle.operations.continuous.policies.Decision.to_dict` -> `Decision.encode`
- `scmle.operations.controller.Tick.to_dict` -> `Tick.encode`
- `scmle.operations.notify.Delivery.to_dict` -> `Delivery.encode`
- `scmle.operations.recovery.Measurement.to_dict` -> `Measurement.encode`
- `scmle.operations.recovery.Outcome.to_dict` -> `Outcome.encode`
- `scmle.operations.respond.Response.to_dict` -> `Response.encode`
- `scmle.operations.signals.Signal.to_dict` -> `Signal.encode`
- `scmle.optimization.optimizers.suggest` -> `Parzen.suggest`
- `scmle.pipeline.kinds.dossier.Curation.from_dict` -> `Curation.decode`
- `scmle.pipeline.kinds.dossier.Curation.to_dict` -> `Curation.encode`
- `scmle.pipeline.recommendations.Recommendation.to_dict` -> `Recommendation.encode`
- `scmle.preparation.pseudo_labeling.Outcome.to_dict` -> `Outcome.encode`
- `scmle.rehearsal.demo.journal.Transcript.to_dict` -> `Transcript.encode`
- `scmle.runners.base.job.Job.to_dict` -> `Job.encode`
- `scmle.runners.base.ledger.Manifest.from_dict` -> `Manifest.decode`
- `scmle.runners.base.ledger.Manifest.to_dict` -> `Manifest.encode`
- `scmle.runtime.budget.boosted` -> `Shape.boosted`
- `scmle.runtime.budget.bootstrap` -> `Shape.bootstrap`
- `scmle.runtime.budget.cheapest` -> `Shape.cheapest`
- `scmle.runtime.budget.factor` -> `Shape.factor`
- `scmle.runtime.budget.floor` -> `Shape.floor`
- `scmle.runtime.budget.grow` -> `Shape.grow`
- `scmle.runtime.budget.predict` -> `Shape.predict`
- `scmle.runtime.budget.reservation` -> `Shape.reservation`
- `scmle.runtime.budget.shrink` -> `Shape.shrink`
- `scmle.runtime.config.overlay` -> `Overlay.read`
- `scmle.runtime.deadline.answer` -> `Host.answer`
- `scmle.runtime.deadline.deliver` -> `Server.deliver`
- `scmle.runtime.deadline.serve` -> `Host.serve`
- `scmle.runtime.engine.layers` -> `Dependency.layers`
- `scmle.runtime.engine.order` -> `Dependency.order`
- `scmle.runtime.engine.ready` -> `Dependency.ready`
- `scmle.runtime.engine.recorded` -> `Classes.recorded`
- `scmle.runtime.engine.stuck` -> `Dependency.stuck`
- `scmle.runtime.engine.vet` -> `Dependency.vet`
- `scmle.runtime.ipc.attach` -> `Helper.attach`
- `scmle.runtime.ipc.launch` -> `Helper.launch`
- `scmle.runtime.ipc.rendezvous` -> `Rendezvous.wait`
- `scmle.runtime.limits.Supervisor.reap` -> `Table.reap`
- `scmle.runtime.limits.execute` -> `Supervisor.execute`
- `scmle.runtime.limits.footprint` -> `Table.footprint`
- `scmle.runtime.limits.guard` -> `Launcher.guard`
- `scmle.runtime.limits.guarded` -> `Launcher.guarded`
- `scmle.runtime.limits.pids` -> `Table.rows`
- `scmle.runtime.limits.preforked` -> `Launcher.preforked`
- `scmle.runtime.limits.prepare` -> `Launcher.prepare`
- `scmle.runtime.limits.residency` -> `Table.residency`
- `scmle.runtime.limits.watermark` -> `Table.watermark`
- `scmle.runtime.logs.bind` -> `Stamp.bind`
- `scmle.runtime.logs.configure` -> `Handler.configure`
- `scmle.runtime.logs.degrade` -> `Degraded.warn`
- `scmle.runtime.plugins.resolve` -> removed (pass a `plugins.Kind`)
- `scmle.runtime.randomness.narrow` -> `Stream.narrow`
- `scmle.runtime.randomness.seed` -> `Stream.path`
- `scmle.runtime.randomness.sequence` -> `Stream.sequence`
- `scmle.runtime.randomness.spawn` -> `Stream.spawn`
- `scmle.runtime.resource_observation.Observation.to_dict` -> `Observation.encode`
- `scmle.runtime.resource_observation.freespace` -> `Observation.freespace`
- `scmle.runtime.resource_observation.inventory` -> `Observation.inventory`
- `scmle.runtime.resource_observation.memory` -> `Observation.memory`
- `scmle.runtime.resource_observation.observe` -> `Observation.observe`
- `scmle.runtime.resource_observation.optionals` -> `Observation.optionals`
- `scmle.runtime.resource_observation.present` -> `Observation.present`
- `scmle.runtime.resource_observation.processors` -> `Observation.processors`
- `scmle.runtime.retry.Retries.read` -> `Retries.decode`
- `scmle.runtime.retry.Retries.to_dict` -> `Retries.encode`
- `scmle.runtime.retry.call` -> `Retries.call`
- `scmle.runtime.retry.transient` -> `Transience.judge`
- `scmle.runtime.scheduler.select` -> `Executor.select`
- `scmle.runtime.state.chain` -> `Machine.chain`
- `scmle.runtime.worker.client` -> `Client.shared`
- `scmle.runtime.worker.handle` -> `Worker.handle`
- `scmle.runtime.worker.main` -> `Worker.main`
- `scmle.runtime.worker.rebuild` -> `Worker.rebuild`
- `scmle.runtime.worker.resolve` -> `Worker.resolve`
- `scmle.runtime.worker.serve` -> `Worker.serve`
- `scmle.security.leaks.Report.to_dict` -> `Report.encode`
- `scmle.storage.conformance.Conformance.to_dict` -> `Conformance.encode`
- `scmle.trail.chain.Verification.to_dict` -> `Verification.encode`
- `scmle.trail.trace.finding.Finding.to_dict` -> `Finding.encode`
- `scmle.unsupervised.clustering.Clustering.to_dict` -> `Clustering.encode`
- `scmle.unsupervised.clustering.assign` -> `Method.assign`
- `scmle.unsupervised.clustering.attempt` -> `Method.attempt`
- `scmle.unsupervised.clustering.compare` -> `Clustering.compare`
- `scmle.unsupervised.clustering.discover` -> `Clustering.discover`
- `scmle.unsupervised.clustering.fit` -> `Method.fit`
- `scmle.unsupervised.clustering.score` -> `Candidate.score`
- `scmle.unsupervised.clustering.stability` -> `Method.stability`
- `scmle.workflow.definition.Step.to_dict` -> `Step.encode`
- `scmle.workflow.definition.Workflow.to_dict` -> `Workflow.encode`
- `scmle.workflow.schedule.Tick.to_dict` -> `Tick.encode`
- `scmle.contracts.events.LOGGER` -> `logger`
- `scmle.runtime.limits.LOGGER` -> `logger`
- `scmle.runtime.plugins.LOGGER` -> `logger`
- `scmle.runtime.resource_observation.LOGGER` -> `logger`
- `scmle.runtime.retry.LOGGER` -> `logger`
- `scmle.runtime.tracing.LOGGER` -> `logger`

### Removed with no one-to-one successor

Folded into a class whose methods split or merged the old work, or dropped
with their last caller; read the module for the replacement.

- `scmle.contracts.evaluation.parts.sanitize`
- `scmle.contracts.evidence.require`
- `scmle.contracts.experiments.Trial.load`
- `scmle.contracts.explanations.PrivacyStatus`
- `scmle.contracts.explanations.require`
- `scmle.contracts.explanations.sanitise`
- `scmle.contracts.lineage.require`
- `scmle.contracts.modalities.blanks`
- `scmle.contracts.observability.require`
- `scmle.contracts.qualification.require`
- `scmle.contracts.records.Migration.apply`
- `scmle.contracts.records.downgrade`
- `scmle.contracts.records.nest`
- `scmle.contracts.records.upgrade`
- `scmle.data.modalities.audio.sample.AudioProbe`
- `scmle.data.modalities.curation.proportions`
- `scmle.data.modalities.document.reader.DocumentSource`
- `scmle.data.modalities.document.reader.LayoutReader`
- `scmle.data.modalities.document.reader.PdfPageReader`
- `scmle.data.modalities.document.sample.bucketize`
- `scmle.data.modalities.geospatial.geometry.CoordinateTransformer`
- `scmle.data.modalities.geospatial.geometry.SpatialJoinPredicate`
- `scmle.data.modalities.geospatial.geometry.unpack`
- `scmle.data.modalities.geospatial.raster.RasterDecoder`
- `scmle.data.modalities.geospatial.raster.projector`
- `scmle.data.modalities.geospatial.tables.measure`
- `scmle.data.modalities.geospatial.tables.members`
- `scmle.data.modalities.graph.identity.identify`
- `scmle.data.modalities.image.PillowModule`
- `scmle.data.modalities.video.frames.Frames.stride`
- `scmle.data.modalities.video.frames.measure`
- `scmle.data.modalities.video.sample.VideoFrameDecoder`
- `scmle.data.modalities.video.sample.VideoProbe`
- `scmle.data.modalities.video.stream.execute`
- `scmle.data.modalities.video.stream.tool`
- `scmle.data.readers.connectors.failure.ConnectorError.serialize`
- `scmle.data.readers.connectors.filesystem.checksum`
- `scmle.data.readers.connectors.layout.Columns.serialize`
- `scmle.data.readers.connectors.locator.bookmark`
- `scmle.data.readers.connectors.locator.unwrap`
- `scmle.data.readers.incremental.evidence.lift`
- `scmle.data.readers.incremental.evidence.lower`
- `scmle.data.readers.incremental.evidence.shift`
- `scmle.data.readers.incremental.store.partition`
- `scmle.data.readers.interchange.tablelike`
- `scmle.data.readers.registry.flatten`
- `scmle.data.readers.registry.lift`
- `scmle.data.readers.registry.lower`
- `scmle.data.readers.registry.nest`
- `scmle.data.readers.registry.shift`
- `scmle.data.readers.streaming.feed.align`
- `scmle.data.readers.streaming.progress.flatten`
- `scmle.data.readers.streaming.progress.nest`
- `scmle.data.readers.streaming.progress.shift`
- `scmle.data.readers.streaming.sampling.budgets`
- `scmle.data.readers.streaming.transaction.lift`
- `scmle.data.readers.streaming.transaction.lower`
- `scmle.data.readers.tabular.canonicalize`
- `scmle.data.readers.tabular.data_hash`
- `scmle.data.readers.tabular.manifested`
- `scmle.data.readers.tabular.raw_source_hash`
- `scmle.data.readers.tabular.read`
- `scmle.data.readers.tabular.schema_hash`
- `scmle.data.readers.tabular.semantic`
- `scmle.deploy.contract.references.enforce`
- `scmle.deploy.contract.references.require`
- `scmle.deploy.contract.references.simple`
- `scmle.models.survival.estimators.kaplan_meier`
- `scmle.models.survival.estimators.stair`
- `scmle.models.uplift.estimators.booster`
- `scmle.models.uplift.estimators.linear`
- `scmle.models.uplift.estimators.model`
- `scmle.optimization.optimizers.choose`
- `scmle.optimization.optimizers.count`
- `scmle.optimization.optimizers.draw`
- `scmle.optimization.optimizers.instantiate`
- `scmle.runtime.budget.refuse`
- `scmle.runtime.deadline.Server.kill`
- `scmle.runtime.limits.ps_table`
- `scmle.runtime.limits.psutil_table`
- `scmle.runtime.limits.tabulate`
- `scmle.runtime.logs.handler`
- `scmle.runtime.randomness.derive`
- `scmle.runtime.randomness.vet`
- `scmle.runtime.resource_observation.observe_windows_memory_gb`
- `scmle.unsupervised.clustering.build`

## Owner rules (Wave B, unblocked refactors)

Refactors held back in super-rounds 1 and 2 because a certificate or a
names-only golden recorded the old code, finished under the lead's
decisions. The new name is on its class (`Class.method`), or the full path
when it moved to another module.

- `scmle.data.splitting.duplicates.group(frame, columns)` -> `Record(columns=columns).group(frame)`
- `scmle.assurance.ledger.bivariate.prune(x, y)` -> `Pair.complete(x, y)`
- `scmle.assurance.ledger.bivariate.untestable(n, note)` -> `Outcome.untestable(n, note)`
- `scmle.assurance.ledger.bivariate.tail_probability` -> `Spearman.tail`
- `scmle.assurance.ledger.bivariate.spearman(x, y, direction)` -> `Spearman().calculate(x, y, direction)`
- `scmle.assurance.ledger.bivariate.kruskal(x, labels, direction)` -> `Kruskal().calculate(x, labels, direction)`
- `scmle.assurance.ledger.bivariate.STATISTICS` -> `Statistic.members`
- `scmle.assurance.ledger.bivariate.Statistic(name)` -> `Statistic.named(name)` (`Statistic.function` removed; `Outcome` is keyword-only)
- `scmle.data.validation.columns.floating` -> `Quantitative.floating`
- `scmle.data.validation.columns.stringify` -> `Text.stringify`
- `scmle.data.validation.columns.objectify` -> `Categorical.objectify`
- `scmle.assurance.admissibility.screen.workload.measure(frame, target, task, cfg, names, groups, block_size)` -> `Workload(frame=..., ..., block=...).measure()`
- `scmle.pipeline.profiler.cap` -> `Profiler.cap`
- `scmle.pipeline.profiler.sieve(inspector, ...)` -> `Profiler.sieve(...)`
- `scmle.pipeline.profiler.extend` -> `Profiler.extend`
- `scmle.pipeline.profiler.summarize` -> `Assay.summarize`
- `scmle.pipeline.profiler.withhold` -> `Assay.withhold`
- `scmle.preparation.wrappers.MonotoneEstimator` -> `Monotone` (`Monotone.wrap` picks the subclass)
- `scmle.preparation.wrappers.MonotoneClassifier` -> `Classifier`
- `scmle.preparation.wrappers.MonotoneRegressor` -> `Regressor`
- `scmle.data.relational.schema.Link(..., cardinality=...)` -> `Link.declare(..., cardinality=...)`, which builds `Lookup` (`many_to_one`) or `Gather` (`one_to_many`)
- `scmle.models.documents.archive.Archive.save/load`, `scmle.models.images.archive.Archive.save/load` -> `scmle.models.packaging.Archive.save/load` (the image load now accepts only layout version 2)
- `scmle.models.documents.archive.digest`, `scmle.models.images.archive.digest` -> `scmle.models.packaging.Archive.checksum`
- `scmle.models.documents.monitor.Monitor.measure(report)` -> `scmle.data.modalities.document.Curation.length`
- `scmle.assurance.charter.contracts.parts.texts(values, name)` -> `scmle.contracts.qualification.Field(name=name).texts(values)`
- `scmle.assurance.charter.contracts.parts.positive(value, name)` -> `scmle.contracts.qualification.Field(name=name).positive(value)`
- `scmle.cli.command.validators` -> `Command.validators`
- `scmle.data.modalities.geospatial.geometry.GeometryError`, `TemporalError`, `SHA256_HEX_LENGTH` -> `scmle.data.modalities.geospatial.identity.GeometryError`, `TemporalError`, `SHA256_HEX_LENGTH` (`Placemark.verify`, `identify` and `timestamp` are inherited from `identity.Stamp`)
- `scmle.data.modalities.geospatial.raster.Picture`, `Scan`, `STRIP`, `GRID`, `NOISE`, `RADIUS` -> `scmle.data.modalities.geospatial.picture.Picture`, `Scan`, `STRIP`, `GRID`, `NOISE`, `RADIUS`
- `scmle.inference.onnx_export` -> `scmle.inference.export` (`Runtime`, `Exporter`, `Gate`) and `scmle.inference.lowering` (`Node` kinds, `Graph`)
- `scmle.inference.onnx_export.load()` -> `export.Runtime.load()` (fields `convert`, `runtime`); `enrol` -> `export.Runtime.enrol`
- `scmle.inference.onnx_export.export(bundle, path)` -> `export.Exporter(bundle).export(path)`; `feed(bundle, frame)` -> `Exporter(bundle).feed(frame)`
- `scmle.inference.onnx_export.verify(bundle, path, frame, tolerance)` -> `export.Gate(bundle).verify(path, frame, tolerance)`; `decode` and `record` likewise on `Gate`; `enough` -> `Gate.enough`
- `scmle.inference.onnx_export.unwrap(fitted)` -> `lowering.Graph.unwrap(fitted)` (a `Graph`; the pipeline is `.model`); `uncast(model)`, `grouping(model)`, `masks(model)` -> `Graph(model).uncast()`, `.grouping()`, `.masks()`; `agree` -> `Graph.agree`; `replace` -> `Node.regroup`
- `scmle.inference.onnx_export.casts(step)`, `imputes(step)` -> `lowering.Node.wrap(step).prepared()`; `grouper(step)`, `leading(step)` -> `Node.wrap(step).grouper()`, `.leading()`; `named` -> `Node.named`; `passthrough` -> `Node.identity`; `SENTINEL`, `CASTS`, `WRAPPERS` -> `lowering`
- `scmle.inference.guard.abandoned()` -> `guard.Admission.abandoned()`; `assess(readiness, admission)` -> `readiness.assess(admission)`; `wellformed`, `mint` -> `guard.Ticket.wellformed`, `Ticket.mint`; `Admission(max_concurrent, timeout_seconds)` -> `Admission(capacity, timeout)`
- `scmle.inference.evidence.Linker().link(path, event_id=, input_fingerprint=, output_fingerprint=, bundle_digest=, timestamp=)` -> `Linker(path).link(event=, payload=, prediction=, bundle=, timestamp=)`; `Linker.load(path)`, `Linker.write(path, record)` -> `Linker(path).load()`, `.write(record)`
- `scmle.inference.evidence.Link` fields `input_fingerprint`, `output_fingerprint`, `bundle_digest`, `graph_digest` -> `payload`, `prediction`, `bundle`, `graph` (keyword-only; stored keys unchanged)
- `scmle.inference.mapping.Mapper(renames, insensitive, whitespace)` is keyword-only
- `scmle.inference.onnx_export.INSTALL_HINT`, `MODEL_WRAPPERS`, `CODES_KEY` -> `scmle.inference.export.HINT`, `WRAPPERS`, `MARKER`
- `scmle.inference.guard.REQUEST_ID_PATTERN` -> `guard.Ticket.pattern`
- `scmle.models.boosting.early_stopping` -> `scmle.models.boosting.stopping`

## Owner rules (Wave B super-round 3)

Module-level functions moved onto their classes and kind ladders replaced
by registered subclasses in models, deep learning, strategies and
evaluation. The new name is on its class (`Class.method`), or the full path
when it moved to another module. Stored keys are unchanged unless noted.

### `scmle.models` and `scmle.models.boosting`

- `scmle.models.boosting.early_stopping.wrap` -> `scmle.models.boosting.stopping.Holdout.wrap`; `Holdout.arm` -> `stopping.Stopper.of(library).arm` (`Lightgbm`, `Xgboost`)
- `scmle.models.conformance.toy` -> `conformance.Toy.draw` (`Binary`, `Multiclass`, `Regression`, `Survival`, `Multitarget`, `Uplift`, `Ranking`, `Ordinal`); `smoke(adapter)`, `searchable(adapter)`, `comply(adapter)` -> `Audit(adapter).smoke()`, `.searchable()`, `.comply()` (deserialisation site key `scmle.models.conformance:Audit.smoke`)
- `scmle.models.custom.register(...)` -> `Registration(...).register(replace=False)`; `rebuild` -> `Registration.adapter`; `unregister` removed (use `plugins.REGISTRY.withdraw`)
- `scmle.models.registry.inventory` -> `Catalog.inventory`; parameters `include_user`, `row_count`, `experimental_models` -> `user`, `rows`, `experimental`; `USER_ADAPTERS`, `ENTRY_POINT_GROUP` removed; `LOGGER` -> `logger`
- `scmle.models.thresholds.argmax` -> `Objective.argmax`; `OBJECTIVES` -> `Objective.kinds`; `heldout(pairs)` -> `Folds(pairs=pairs).heldout()`; `rewrap` -> `Wrapper.rewrap` (`Classifier`, `Segmenter`); `MIN_GROUP_ROWS`, `NUMERIC_BANDS`, `NUMERIC_LEVELS` -> `QUORUM`, `BANDS`, `LEVELS`
- `scmle.models.ensembles.STACK_FOLDS`, `MIN_MEMBERS` -> `FOLDS`, `QUORUM`

### `scmle.models.deeplearning`

- `scmle.models.deeplearning.estimators.NetworkEstimator` -> `estimators.Estimator`; `CHECKPOINT_SCHEMA_VERSION` -> `VERSION`; the worker retry loop and `remember` -> `estimators.Remote` (`Remote.relay`, `Remote.remember`)
- `scmle.models.deeplearning.estimators.TorchClassifier`, `TorchRegressor` -> `scmle.models.deeplearning.torch.Classifier`, `Regressor`
- `scmle.models.deeplearning.estimators.TabPfnClassifier`, `TabPfnRegressor`, `Tabpfn` -> `scmle.models.deeplearning.tabpfn.Classifier`, `Regressor`, `Tabpfn`
- `scmle.models.deeplearning.estimators.KerasClassifier`, `KerasRegressor`, `Keras` -> `scmle.models.deeplearning.keras.Classifier`, `Regressor`, `Keras`
- `scmle.models.deeplearning.estimators.Settings.dense`, `engines.network.Network.dense`, `foundation.Learner.rows` -> `contracts.Boundary.dense`
- `scmle.models.deeplearning.networks.Network.accelerated`, `Tabpfn.accelerated` -> `networks.Hosted.accelerated` (the base of both)
- `scmle.models.deeplearning.embeddings.embed`, `available`, `describe`, `MODELS` -> `Embedder.shared`, `Embedder.available`, `Embedder.describe`, `Embedder.models`
- `scmle.models.deeplearning.contracts.resolve` -> `Boundary.resolve`; `Checkpoint.schema_version` -> `Checkpoint.version` (stored key `schema_version`); `validate(expected_width=)` -> `validate(width=)`
- `scmle.models.deeplearning.architectures.ARCHITECTURES` -> `Architecture.registry`; `Affine` takes `source` and `target`
- `scmle.models.deeplearning.engines.descent.OPTIMIZERS` -> `Optimizer.pick` (`Adam`, `Adamw`, `Sgd`, `Rmsprop`, `Lbfgs`); `CLASSIFIER_LOSSES`, `REGRESSOR_LOSSES` removed
- `scmle.models.deeplearning.training.batching(setting, rows)` -> `Batching(setting=...).size(rows)`; `anneal(step, kind, ...)` -> `Schedule.pick(kind=..., base=..., warmup=..., total=...).rate(step)` (`Constant`, `Cosine`)
- `scmle.models.deeplearning.keras_engine.load` -> `Trainer.load`
- `scmle.models.deeplearning.jepa.Embedder.explanation`, `Embedder.inference` forwarders removed

### `scmle.preparation.strategies`

- `scmle.preparation.strategies.registry` removed: `lookup(name)` -> `interface.Strategy.lookup(name)`; `STRATEGIES`, `DEFAULT_NAMES`, `EXPERIMENTAL`, `OPT_IN` -> `Strategy.defaults()`, `Strategy.experimental()`, `Strategy.optionals()`

### `scmle.evaluation`

- `scmle.evaluation.backtest.origins`, `report`, `score` -> `Origin.table`, `Origin.report`, `Origin.errors`; `repeat` -> `Seasonal.repeat`
- `scmle.evaluation.balance.randomisation`, `contrast`, `impute` -> `Balance(...).test()`, `Balance.contrast`, `Balance.impute`
- `scmle.evaluation.bias_variance.decompose`, `collect`, `estimate`, `partition` -> `Refits.decompose`, `.collect`, `.estimate`, `.partition`; `arbitrate` -> `Decomposition.arbitrate`
- `scmle.evaluation.bootstrap.draw`, `resample` -> `Resampler(...).draw()`, `Sample.resample`; `align`, `studentize`, `divide`, `expose` -> `Sample.align`, `.studentize`, `.divide`, `Influence.expose`/`Influence.responses`; `redraw` removed; `Uncertainty.cost` -> `Cost.of(inputs).seconds()` (`Regression`, `Survival`)
- `scmle.evaluation.bootstrap.Cache`, `Replay`, `RegressorReplay`, `ROLES`, `columns` -> `scmle.evaluation.caching.Cache`, `Replay`, `Regressor`, `ROLES`, `Cache.columns`; the cache is picked by `Cache.of(task)`
- `scmle.evaluation.comparison.pair` -> `Comparison.pair`
- `scmle.evaluation.concordance.harrell` -> `Cindex.harrell`
- `scmle.evaluation.confidence.bound`, `inflation` -> `Folds(...).bound()`, `Folds.inflation`
- `scmle.evaluation.conformal.Calibrator` split into `Regression` (`interval`, `reweight`, `calibrate`) and `Classification` (`sets`, `classify`, `margins`), registered by kind; `Margins` folded into `Classification`; `quantile`, `quantiles` -> `Weighted.quantile`, `Weighted.quantiles`; `cvplus` -> `Plus(...).bounds()`; `cutoff`, `representatives` -> `Calibrator.cutoff`, `Calibrator.representatives`; per-kind conformity scores -> `Calibrator.conformity`
- `scmle.evaluation.coverage.clopper_pearson`, `deficit` -> `Binomial.interval`, `Binomial.deficit`; `stepdown` -> `Holm.rejected`; `classwise`, `grade`, `report`, `stratify`, `summarise`, `undercovered` -> `Coverage.classwise`, `.grade`, `.report`, `.stratify`, `.summarise`, `.undercovered`
- `scmle.evaluation.criteria.check` -> `Criterion.check`
- `scmle.evaluation.cv_plus.strategize`, `holdouts`, `measure` -> `Plan.strategize`, `.holdouts`, `.measure`
- `scmle.evaluation.diagnostics.clock`, `skipped`, `worst` -> `Input.clock`, `Diagnostic.skipped`, `Errors.worst`; the classification and regression error ranking -> `Triage.rank` (`Confidence`, `Absolute`)
- `scmle.evaluation.envelope.canon`, `lowercase`, `require` -> `Envelope.canon`, `.lowercase`, `.require`
- `scmle.evaluation.exchangeability.compare`, `conformity`, `describe` -> `Exchangeability.compare`, `.conformity`, `.describe`
- `scmle.evaluation.fairness.Fairness` split into `Selection` and `Bias` (`rates`); `Fairness.binary`, `numeric`, `summarise` -> `Selection.rates`, `Bias.rates`, `Selection.summarise`
- `scmle.evaluation.fit_health.assess`, `sanity` -> `Health.assess`, `Health.sanity`; parameters now `training`, `validation`, `baseline`, `maximize`; fields `train_gain`, `validation_gain` -> `training`, `validation` (stored keys `gains.training`, `gains.validation`)
- `scmle.evaluation.forecast.mae`, `mase`, `smape` -> `Misses.mae`, `.mase`, `.smape`; `actuals`, `persist` -> `Forecast.actuals`, `Forecast.persist`; the metric kinds -> `Scaled`, `Insample`, `Absolute`, `Symmetric`
- `scmle.evaluation.forecasting.backtest`, `run` -> `Backtest.roll`, `Backtest.run`; `origins`, `gather`, `pad`, `spread`, `stack` -> `Rolling.origins`, `.gather`, `.pad`, `.spread`, `.table`; `contenders`, `spacing` -> `Spec.contenders`, `Spec.spacing`; `averages`, `compare`, `finite`, `mean` -> `Backtest.averages`, `.compare`, `.finite`, `.mean`
- `scmle.evaluation.ipcw.reweight`, `uno` -> `Censoring.reweight`, `Censoring.uno`
- `scmle.evaluation.learning_curve.compute`, `judge` -> `Curve.compute`, `Curve.judge`; `adapt`, `reads`, `relabel` -> `Scoring.adapt`, `.reads`, `.relabel`
- `scmle.evaluation.metrics.register(name, score_function, greater_is_better, task_types, response_method, replace)` -> `metrics.CATALOG.enrol(name, function, maximize, kinds, method, replace)`; `positive` -> `Repertoire.positive`; `LOGGER` -> `logger`
- `scmle.evaluation.mitigation.judge` -> `Mitigation.judge` (parameters `trigger_gap`, `min_reduction`, `max_accuracy_cost` -> `trigger`, `reduction`, `cost`); `cutoffs`, `gap`, `rates` -> `Rate.cutoffs`, `.gap`, `.rates` (`Parity`, `Opportunity`)
- `scmle.evaluation.multitarget.FUNCTIONS` -> `Joint` subclasses (`Hamming`, `Subset`, `Micro`, `Macro`, `Relative`, `Rsquared`)
- `scmle.evaluation.nested.nest`, `average` -> `Scores.nest`, `Scores.average`
- `scmle.evaluation.ordinal.distance`, `kappa` -> `Distance`, `Kappa` (`Ordinal.measure`)
- `scmle.evaluation.policies.derive`, `release` -> `Policy.derive`, `Policy.release`
- `scmle.evaluation.proper_scores.crps`, `pinball`, `winkler`, `mase`, `naivescale`, `weighted_interval_score` -> `Observed.crps`, `.pinball`, `.winkler`, `.mase`, `.scale`, `.interval`
- `scmle.evaluation.quantile.corridor` -> `Quantiles.corridor`; `Intervals.native` removed
- `scmle.evaluation.ranking.FUNCTIONS` -> `Metric` subclasses (`Ndcg`, `Precision`, `Recall`, `Reciprocal`, `Topk`); `group`, `sort`, `cumulate`, `ndcgs` -> `Queries.group`, `.sort`, `.cumulate`, `.ndcgs`
- `scmle.evaluation.reconcile.aggregate`, `mint`, `shrunk_covariance`, `measure` -> `Hierarchy.aggregate`, `.mint`, `.shrink`, `.incoherence`
- `scmle.evaluation.reliability.topclass` -> `Confidence.topclass`
- `scmle.evaluation.resampling` closed-form influences (`square`, `rank`, `match`, `balance`, `harmonize`, `average`, `LABELS`, `Precision`, `Queries`) -> `scmle.evaluation.influence.Influence` subclasses (`Square`, `Rank`, `Match`, `Balanced`, `Harmonize`, `Average`, `Precision`, `Queries`); `apportion`, `mean`, `separate` -> `Influence.apportion`, `Influence.mean`, `Queries.separate`
- `scmle.evaluation.resampling.window`, `cutoff`, `length` -> `Series.window`, `.cutoff`, `.length`; `circle`, `edge`, `expand`, `student`, `widen` -> `Blocks.circle`, `.edge`, `.expand`, `.student`, `.widen`; `attempt`, `choose`, `fixed`, `influence` -> `Block.attempt`, `.choose`, `.fixed`, `.influence`
- `scmle.evaluation.resources.measure` -> `Usage.measure`
- `scmle.evaluation.reweighing.weigh`, `bins`, `discretise` -> `Reweighing.weigh`, `.bins`, `.discretise`
- `scmle.evaluation.selection` uncertainty and tie-break kinds -> `Uncertainty` (`Exact`, `Standard`, `Posterior`) and `Tiebreak` (`Simpler`, `Steadier`); `Averager.equivalent` -> `Uncertainty.equivalent`
- `scmle.evaluation.sensitivity.analyze` -> `Sensitivity.analyze`; `reseeded`, `resplit`, `variability` -> `Trials.reseeded`, `.resplit`, `.variability`; `jitter`, `noisy` -> `Jitter.curve`, `Jitter.noisy`; `summarise` -> `Spread.summarise`
- `scmle.evaluation.shift.Adversary.odds` -> `Odds` (`report`, `summary`)
- `scmle.evaluation.shift_weights.weigh`, `kish` -> `Ratios.weigh`, `Ratios.kish`
- `scmle.evaluation.survival.brier`, `auc` -> `Brier`, `Auc` (`Survival.measure`; `Survival` loses its `kind` field); `brier_scores`, `censor`, `horizons`, `survivor` -> `Censored.scores`, `.censor`, `.horizons`, `.survivor`
- `scmle.evaluation.task_gate.cap`, `load`, `status` -> `Gate.cap`, `.load`, `.status`
- `scmle.evaluation.uplift.qini`, `lift` -> `Qini`, `Lift` (`Incrementality.measure`; `Incrementality` loses its `kind` field); `average`, `gains` -> `Trial.average`, `Trial.gains`; `randomised` -> `Propensity.randomised`
- the `require` re-exports of `scmle.evaluation.parameter_estimation`, `sequential` and `longitudinal` removed

## Owner rules (Wave B super-round 4)

Module-level functions moved onto the classes that own their data and kind
ladders replaced by registered subclasses in the detectors, parameter
estimation, sequential, longitudinal, calibration, explainability, charter,
framing, certificates, artifacts, bundle and coverage packages. The new
name is on its class (`Class.method`), or the full path when it moved to
another module. Records named here became keyword-only. Stored keys are
unchanged unless noted. Package re-exports of these packages are removed:
import every name from the module that defines it.

### `scmle.assurance.detectors`

- `scmle.assurance.detectors.hashing.documentation`, `digest` -> `Source(text=...).documentation()`, `.digest()`; `fingerprint(*objects)` -> `Code(objects=...).digest()`; `checksum(parts)` -> `Corpus(...).digest()`; `require` -> `Sha.require`
- `scmle.assurance.detectors.intervals.bound`, `interval` -> `Method.named(name).bounds(...)` (`Wilson`, `Exact`) and `Proportion.interval`
- `scmle.assurance.detectors.certificates.certify`, `demote`, `audit` -> `Certification.certify`, `Authority.demote`, `Store.audit`; the package re-exports of `certificates` are removed
- `scmle.assurance.detectors.duplicates.verbatim`, `approximate`, `resemble`, `standardize`, `flag`, `assess` -> `Detector.verbatim`, `.approximate`, `.resemble`, `.standardize`, `.flag`, `.assess`; `clopper_pearson` -> `Detector.bracket`
- `scmle.assurance.detectors.labels.encode` -> `Noise.encode`; `model`, `heldout`, `integrate`, `margins`, `hoeffding`, `sample`, `detect` -> `Detector.model`, `.heldout`, `.integrate`, `.margins`, `.hoeffding`, `.sample`, `.detect`; `cutoffs`, `assign`, `mislabeled` -> `Confident.cutoffs`, `.assign`, `.mislabeled`; `noisiness`, `ppi` -> `Rate.measure`, `Rate.ppi`
- `scmle.assurance.detectors.minhash.similarity`, `shingles`, `tokens` -> `Shingling.similarity`, `.shingles`, `.tokens`; `hashes`, `signatures` -> `Hasher.hashes`, `.signatures`; `jaccard`, `candidates`, `links`, `group`, `pairs`, `flags` -> `Bands.jaccard`, `.candidates`, `.links`, `.group`, `.pairs`, `.flags`
- `scmle.assurance.detectors.missingness.em`, `group`, `expect`, `measure` -> `Moments.estimate`, `.group`, `.expect`, `.measure`; `little_mcar_test`, `normalize` -> `Mcar.test`, `Mcar.normalize`; `ranksum`, `crossfit`, `predict` -> `Predictability.ranksum`, `.crossfit`, `.predict`; `numerics`, `investigate` -> `Missingness.numerics`, `.investigate`; `tipover` -> `Sensitivity.tipover`
- `scmle.assurance.detectors.outliers.standardize`, `outside`, `triage`, `misrecorded` -> `Provenance.standardize`, `.outside`, `.triage`, `.misrecorded`; `summary` -> `Triage.summary`
- `scmle.assurance.detectors.pipeline.run` -> `Findings.run` (the steps are registered `Step` subclasses: `Duplication`, `Gaps`, `Flips`, `Triaging`); `adjudication` -> `scmle.assurance.detectors.registry.Identity.authority`
- `scmle.assurance.detectors.sentinels.pitch`, `expect`, `spot` -> `Suspect.pitch`, `.expect`, `.spot`; `scour` -> `Dictionary.scour` (`Dictionary` fixes its own `kind` and no longer accepts `kind=`); `hunt`, `coded`, `nullify`, `placeholders` -> `Sentinels.hunt`, `.coded`, `.nullify`, `.placeholders`
- `scmle.assurance.detectors.trace.steady`, `owned`, `references`, `resolve`, `digest`, `PACKAGE` -> `Trace.steady`, `.owned`, `.references`, `.resolve`, `.digest` and the `Trace` package field

### `scmle.certificates`

- `scmle.certificates.descriptive` -> `Warrant.descriptive`
- `scmle.certificates.locate`, `read`, `inputs`, `examine`, `review` -> `Shelf(name=, directory=None).path`, `.read()`, `.inputs()`, `.examine(gates)`, `.review(detectors)`

### `scmle.evaluation.parameter_estimation`

- the estimator dispatch is a registered `method.Method` subclass chosen by `Config.estimator`: `linear.ols`, `logistic`, `logit` -> `linear.Linear.fit`, `Logistic.fit`, `Logistic.solve`; `bayesian.bayes`, `conjugate`, `ate` -> `bayesian.Bayesian.fit`, `Bayesian.verify`, `Effect.verify`; `causal.balance`, `ipw`, `dr` -> `causal.Binary.fit`, `Inverse.weigh`, `Augmented.score`; `continuous.reweight`, `density`, `dose` -> `continuous.Continuous.fit`, `Density.fit`, `Dose.regress`; `hierarchical.nest`, `moments`, `slopes` -> `hierarchical.Hierarchical.fit`, `Pilot.intercept`, `Pilot.slope`; `estimate.compute` -> `Method.create(policy).fit(sample)`
- `scmle.evaluation.parameter_estimation.infer` -> `estimate.Estimator.infer`; `estimate.summarise`, `ingest` -> `Estimator.summarise`, `inputs.Sample.ingest`; `inputs.admit`, `condition` -> `method.Method.admit`, `estimate.Estimator.condition`; `inputs.screen` -> the `Method.screen` override; `inputs.imprint`, `absorb`, `check`, `validate`, `prepare`, `clustering` -> `Sample.imprint`, `.absorb`, `.check`, `.validate`, `.prepare`, `.clustering`
- `Config.bayesian`, `causal`, `nesting`, `confine` -> the `Method.declare` and `Method.confine` overrides
- `estimate.Doubly` -> `robust.Robust` (the registered `continuous_aipw_ate` estimator); `robust.Reference.check` -> `Robust.recompute`; `robust.Record` -> `Nuisance`; `Robust.nuisances`, `regress`, `influence` -> `Nuisance.fit`, `Nuisance.regress`, `Nuisance.influence`
- `linear.Covariance`, `Independent`, `Heteroskedastic`, `Clustered` -> `scmle.evaluation.parameter_estimation.covariance.Covariance`, `Independent`, `Heteroskedastic`, `Clustered`; `linear.covariance` -> the `Linear.covariance` and `Logistic.covariance` methods over `Covariance.sandwich`
- `weighting.dispersion`, `center`, `tally` (later `weighting.Dispersion`, `Iid`, `Clustered`) -> `covariance.Covariance.disperse`, `Covariance.center`, `covariance.Clustered.tally`; `weighting.hajek`, `aipw` -> `Weighting.hajek`, `Weighting.aipw`; `outcomes` -> `Arms.predict`
- `continuous.Equations` -> `continuous.Dose` (`influence`), `covariance.Covariance.stacked`, `Covariance.units` and `Covariance.dof`; `continuous.dosage`, `cap` -> `Continuous.dosage`, `.cap`; `weigh`, `recompute` -> `Density.weigh`, `.recompute`
- `crossfitting.nuisance`, `crossfit`, `caveats` -> `Nuisance.fit`, `.crossfit`, `.caveats`; `holdout`, `train`, `interleave`, `overlap`, `propensities` -> `Training.holdout`, `.train`, `.interleave`, `.overlap`, `.propensities`
- `causal.arms`, `confound`, `positivity` -> `Binary.arms`, `.confound`, `.positivity`; `augment` -> `Augmented.augment`
- `bayesian.dichotomous` -> `Effect.dichotomous`; `credible`, `update` -> `Bayesian.credible`, `.update`; `conform` -> `declaration.Prior.conform`
- `hierarchical.recheck`, `pool`, `start` -> `Hierarchical.recheck` (overridden by `Moments` and `Restricted`), `Hierarchical.pool`, `Pilot.start`; `fit_hierarchical_random_slope` -> `Hierarchical.fit`
- `audit.crosscheck`, `mirror`, `dense` -> `Audit.crosscheck`, `.mirror`, `.dense`; `reference_hierarchical_random_slope`, `reference_hierarchical_random_slope_reml` -> `Audit.slope`, `Audit.restricted`
- `mixed.solve`, `settle` -> `System.solve`, `.settle`; `project`, `columns`, `marginal`, `precisions`, `diagnose` -> `Effects.project`, `.columns`, `.marginal`, `.precision`, `.diagnose`; `distinct`, `assemble`, `gls`, `profile`, `slope`, `intercept`, `shrink` -> `Mixed.distinct`, `.assemble`, `.gls`, `.profile`, `.slope`, `.intercept`, `.shrink`
- `reml.begin`, `search`, `record`, `vet` -> `Search.begin`, `.run`, `.record`, `.vet`; `optimise`, `score`, `fit`, `deviance` -> `Reml.optimise`, `.score`, `.fit`, `.deviance` (`Reml` extends `mixed.Mixed`); `decode` -> `mixed.Effects.decode`
- `references.horvitz`, `augmented`, `crossfit`, `refold`, `bfgs`, `verdict` -> `Reference.horvitz`, `.augmented`, `.crossfit`, `.refold`, `.bfgs`, `.verdict`
- `resampling.hierarchical_bootstrap_sensitivity`, `causal_bootstrap_sensitivity` -> `Bootstrap.build(...).sensitivity(...)` (`Grouped`, `Plain`, `Linear`, `Logistic`); `clone` -> `Resampled.cluster`; `draw`, `rerun`, `replicate`, `checks` -> `Resampled.draw`, `.rerun`, `.replicate`, `.checks`; `digest`, `intervals` -> `Bootstrap.digest`, `.intervals`
- `sensitivity.reprior`, `transport`, `perturb`, `sample` -> `Perturbation.reprior`, `.transport`, `.perturb`, `.sample`
- `report.Estimation` and `Fit` are keyword-only

### `scmle.evaluation.sequential`

- `panel.conform`, `situate`, `numericize`, `nonrepeating`, `prepare`, `chronologize`, `order`, `pretreat` -> `Panel.conform`, `.situate`, `.numericize`, `.nonrepeating`, `.prepare`, `.chronologize`, `.order`, `.pretreat`; `tabulate`, `estimator.arrange`, `weighting.confound`, `augmentation.recall` -> `Matrices.tabulate`, `.arrange`, `.confound`, `.recall`
- `weighting.regress`, `solve`, `predict`, `overlap` -> `Logit.fit`, `Logit.predict`, `Logit.overlap`; `kish` -> `Weights.kish`; `average`, `covary` -> `report.Estimate.average`, `.covary`
- `weighting.periodize`, `imprint` (later `report.Diagnostics.label`, `Panel.imprint`) -> `panel.Frame.label`, `Frame.imprint` (both panels extend `Frame`); period labels of Python `datetime` values are now ISO 8601 with a `T`
- `weighting.trim`, `CRUMP` -> `estimator.Crump.threshold`, `Crump.factor`; `estimator.restrict`, `select` -> `Trimmer.restrict`, `Crump.select`; `declaration.TRIMMING` -> `declaration.Trimmer.rules` (`Untrimmed`, `Crump`; `Trimmer` now lives in `declaration`); `Config.encode` always writes `trimming`
- `estimator.record` -> `report.Diagnostics.record`; `accumulate` -> `Stabilized.accumulate`; `compare`, `summarize`, `qualify` -> `Estimator.compare`, `.summarize`, `.qualify`; `Estimator.contrast`, `DIFFERENCE` -> `report.Contrast.difference`
- `augmentation.partition`, `FOLDS` -> `declaration.Config.partition`, `FOLDS`; `project`, `crossfit` -> `Regime.project`, `.crossfit`; `augment`, `recompute`, `audit` -> `Augmentation.augment`, `.recompute`, `.audit`
- `sandwich.propagate`, `differentiate`, `jackknife` -> `Stack.propagate`, `.differentiate`, `.jackknife`

### `scmle.evaluation.longitudinal`

- `panel.conform`, `situate`, `numericize`, `prepare`, `monotone`, `chronologize`, `pretreat` -> `Panel.conform`, `.situate`, `.numericize`, `.prepare`, `.monotone`, `.chronologize`, `.pretreat`
- `weighting.periodize`, `imprint` (later `Panel.label`, `Panel.imprint`) -> `scmle.evaluation.sequential.panel.Frame.label`, `Frame.imprint`
- `weighting.regress` (later `Weighting.regress`) -> `scmle.evaluation.sequential.weighting.Logit.fit`; `kish` (later `Weighting.kish`) -> `scmle.evaluation.sequential.weighting.Weights.kish`; `weigh` -> `Weighting.weigh`
- `weighting.sandwich`, `referee` -> `Periods.sandwich`, `Periods.referee` (the referee returns `Check` and `Reference` records); `periodise` (later `Period.assemble`) -> `weighting.Wave.assemble`
- `estimator.summarize`, `qualify` (later `Estimator.summarize`, `qualify`) -> `report.Summary` and `report.Scope`; the wave and contrast dicts are `Wave` and `Contrast` records (stored keys unchanged)
- `declaration.SHA256_HEX_LENGTH` removed

### `scmle.evaluation.calibration` and `scmle.evaluation.shift_weights`

- `hazard.meier`, `quartiles`, `horizon`, `survival` -> `Hazard.meier`, `.quartiles`, `.horizon`, `Hazard.observe(...).claim()`
- `labels.ordinal`, `multilabel` -> `Labels.ordinal`, `Labels.multilabel`
- `relevance.chance`, `gain`, `crossfit`, `ranking` -> `Relevance.chance`, `.gain`, `.crossfit`, `Relevance.observe(...).claim()`
- `treatment.area`, `spread`, `effects`, `bootstrap`, `uplift` -> `Uplift.area`, `.spread`, `.effects`, `.bootstrap`, `Uplift.observe(...).claim()`
- `verdict.bernoulli`, `partition`, `deviation`, `vector`, `probable` -> `Check.bernoulli`, `Check.partition`, `Group.deviation`, `Values.vector`, `Values.probabilities`
- `scmle.evaluation.shift_weights.Ratios.kish` -> `scmle.evaluation.sequential.weighting.Weights.kish`

### `scmle.explainability`

- `quality.validate` -> `Thresholds.bound`; `rank`, `topk`, `decompose` -> `Ranking.decode`, `Ranking.overlap(reports, top=)`, `Ranking.decompose(..., top=)`; `truth` -> `Comparison.judge`; `referee` -> `Suite.referee`; `evaluate`, `score` -> `Evaluation.assess`, `Evaluation.fidelity`
- `interaction.rank` -> `Pairwise.rank`; `Pairwise.score`, `dependence.Dependence.numerify` -> `scmle.explainability.response.Response.score`, `Response.numerify` (`Regression`, `Binary`, `Multiclass`)
- `counterfactual.Recourse.propose`, `measure`, `cost` -> `Lever.read`, `Lever.cost` (`Recourse.levers` replaces `Recourse.values` and `Recourse.scales`)
- `suite.validate`, `substantiate` -> `Provenance.identify`, `Provenance.substantiate`; `panoply()` -> `PANOPLY`

### `scmle.assurance.charter`

- `contracts.parse`, `template` -> `Charter.parse`, `Charter.template`; `revive` folded into `Charter.decode`
- `sealing.envelope`, `inscribe`, `lift`, `check`, `read` and `contracts.deserialize`, `peek` -> `sealing.File(path=...).envelope`, `.inscribe`, `.lift`, `.check`, `.read`, `.deserialize`, `.peek`; `sealing.permit`, `tighter` -> `Amendment.permit`, `Amendment.tighter`
- `feasibility.assess`, `halfwidth` -> `Feasibility.assess`, `Feasibility.halfwidth`; `combine`, `n_required_mean`, `n_required_correlation`, `n_required_two_proportions`, `detect`, `detectability`, `resolution` -> `Design.combine`, `.means`, `.correlations`, `.proportions`, `.detect`, `.detectability`, `.resolution`; `confine`, `require`, `countable` -> `Number.confine`, `.require`, `.countable`
- `causal.adjusters`, `vet` -> `Question.adjusters`, `Question.vet`
- `decision.check`, `confine` -> `Share.check`, `scmle.contracts.qualification.Field.positive`
- `ingest.nonnegative` -> `Tolerances.nonnegative`

### `scmle.assurance.framing`

- `costs.net_benefit`, `net_benefit_all`, `net_benefit_none` -> `Outcomes.benefit`, `Outcomes.everyone`, `Outcomes.nobody`; `odds`, `dichotomous`, `pair`, `price`, `benefits`, `trace` -> `Outcomes.odds`, `.dichotomous`, `.pair`, `.price`, `.benefits`, `.trace`; `baseline.advantage` -> `costs.Outcomes.advantage`
- `baseline.vector`, `factorize`, `ttest` -> `Clustered.vector`, `.factorize`, `.ttest`; `screen`, `authority`, `gauge` -> `Selectivity.screen`, `.authority`, `.gauge`; `register`, `fingerprint` -> `Registration.freeze`, `Registration.fingerprint`
- `claim.rig`, `judge` -> `Claim.rig` (with the `column` and `group` keywords), `Claim.judge`; `solidify` -> `Regression.solidify`; `jsonable` -> `Selection.jsonable`; `claim.cap`, `provenance.grade`, `draft.attribute` -> `provenance.Filling.cap`, `Filling.grade`, `Filling.attribute`
- `feasibility.intraclass`, `judge`, `assess` -> `Verdict.intraclass`, `.judge`, `.assess`
- `questions.tipover`, `ask` -> `Unknown.tipover`, `Unknown.ask`
- `refusal.instruct`, `draw`, `digest` -> `Poll.instruct`, `.draw`, `.digest`; `members`, `jaccard` -> `Population(frame).members`, `Population.jaccard`; `canonical` -> the `Slot.canonical` override (`Slot.named` picks `Unit` or `Population`); `consensus`, `refuse` -> `Consensus.reach`, `Consensus.refuse`; `ceiling` -> `Calibration.ceiling`; `dump` -> `draft.records.Draft.dump`
- `draft.frame(...)` -> `draft.framer.Framer(...).frame()` (with the `cost`, `column` and `pilot` keywords); `mismatch`, `consult`, `interview`, `screen` -> `Framer.mismatch`, `.consult`, `.interview`, `.screen`; `refused`, `emit` -> `records.Draft.refused`, `Draft.emit`
- `draft.filling.normalise`, `mentioned`, `prefill`, `assemble`, `linkage` -> `records.Request.normalise`, `.mentioned`, `.prefill`, `.assemble`, `.linkage`; `vet`, `audit`, `order` -> `filling.Sample.vet`, `.audit`, `.order`

### `scmle.assurance` coverage

- `coverage_run.claim`, `report` -> `Served.claim(task, levels=, tolerance=, split=, charter=, columns=)`, `Served.report(..., digest=)`; `regressions`, `classwise` -> `Intervals.measure`, `Sets.measure`; `INTERVAL_TASKS`, `SET_TASKS`, `REGRESSION_METHODS`, `SET_METHODS`, `SET_MODES` -> the `tasks`, `methods` and `modes` class variables of `Intervals` and `Sets` (`Served.find`, `Served.calibrated`, `Served.serving`); `declare` -> `coverage_slices.Gate.declare`; the `claim_sha256` parameters -> `digest`
- `coverage_confirm.principal`, `prefreeze`, `registration`, `shortfall`, `decide`, `held` -> `Choice.principal`, `.prefreeze`, `.registration`, `.shortfall`, `.decide` (at the choice's own `alpha`), `.held`; `rig`, `assess`, `capped`, `abstain` -> `Confirmation.rig`, `.assess`, `.cap`, `.abstain`
- `coverage_slices.FlagGate` -> `Gate` (record key map updated); `fingerprint`, `flag`, `summary` -> `Gate.fingerprint`, `Gate.read` (with `Gate.judge`), `Gate.summary`; `bucket` -> `Column(values=, reference=).bucket()`

### `scmle.artifacts` and `scmle.artifacts.bundle`

- `reproducibility.reread`, `compare`, `admit`, `identify` -> `Facts.read`, `Facts.compare`, `Facts.admit`, `Facts.identify`; `judge` -> `Comparison.judge`; `tolerance_std`, `DEFAULT_TOLERANCE_STD` -> `tolerance`, `TOLERANCE`
- `explanation_report.pretty` -> `Renderer.pretty`; `Renderer.document` parameters `method_name`, `evidence_links` -> `method`, `links`
- `results.Run.save`, `predict`, `predict_proba`, `explain` removed: use `Run.bundle.save`, `.predict`, `.predict_proba`, `.explain`
- `Bundle.predict_interval`, `predict_set` -> `Bundle.interval`, `Bundle.sets`; `intervals.Intervals.jackknife`, `reweight` -> `Jackknife.bounds`, `Residual.reweight` (registered `Method` subclasses `Residual`, `Quantile`, `Jackknife`)
- `archive.unpack`, `authenticate` -> `Snapshot.read`, `Snapshot.authenticate`; `resolve`, `unpickle`, `pipeline`, `hydrate`, `restore` -> `Members.resolve`, `.unpickle`, `.pipeline`, `.hydrate`, `.restore`; `archive.admit`, `model.stamp`, `provenance.truncate`, `obstacles` -> `provenance.Manifest.admit`, `.stamp`, `.truncate`, `.obstacles`; `layout.shasum` -> `Manifest.checksum`
- `environment.inventory`, `revision`, `state`, `pools`, `detect` -> `Environment.inventory`, `.revision`, `.state`, `.pools`, `.detect` (`Environment.current()`)
- `seal.sign`, `verify` -> `Signature.sign`, `Signature.verify`; `tombstone.mark`, `read`, `enforce` -> `Tombstone.mark`, `.read`, `.enforce`
- `model.brier`, `levels`, `describe` -> `Calibration.brier` (registered `Platt`, `Isotonic`, `Dirichlet`), `Training.levels`, `Training.describe`; `Core.remember`, `atypical` -> `outputs.Outputs.remember`, `.atypical`
- `outputs.newest`, `Outputs.predict_survival`, `forecast`, `rank` -> `scmle.artifacts.bundle.special.Special.newest`, `.predict_survival`, `.forecast`, `.rank`
- the schema's optional columns are read from the new `scmle.models.thresholds.Wrapper.optional` property; `explanation.Goal` (`Label`, `Range`) picks the counterfactual goal

## Owner rules (Wave B super-round 5)

Module-level functions moved onto the classes that own their data and kind
ladders replaced by registered subclasses in the decision, custody,
admissibility, leakage screen, robustness, ingest, causal, monitoring,
claims audit and deployment ledger packages. The new name is on its class
(`Class.method`), or the full path when it moved to another module. Records
named here became keyword-only. Stored keys are unchanged unless noted.
Nothing keeps an alias: replace the old name to migrate.

### `scmle.decision` and `scmle.decision.constraints`

- `anytime.bets`, `grow` -> `Mixture(null=, size=).bets()`, `.grow(unit)`; `accumulate`, `bound` -> `Stream.accumulate(values, size)`, `Stream.bound(values, alpha, size, steps)`; `fractional` -> `Stream.fractional`; `deviations`, `contrasts`, `clamped` -> the `Stream` classmethods of the same names; `DIRECTIONS` and the `direction` field removed: build `Upper` (`greater`) or `Lower` (`less`); `Martingale` is keyword-only
- `anytime.transform`, `centers`, `recentre` -> `design.Allocation(probability=).transform(arm, outcome, center)`, `Allocation.centers`, `Allocation.recentre(arm, outcome, null, kind=, sign=)`
- `design.assign`, `mismatch`, `weigh`, `srm` -> `Allocation(probability=).assign`, `.mismatch`, `.weigh`, `.srm`; `size`, `simulate` -> `Control(rate=).size(delta, ...)`, `Control(rate=).simulate(plan, effect, runs, seed)`
- `missing.contrast(arm, observed, assignment_prob, level)` -> `Attrition(probability=, level=).contrast(arm, observed)`
- `netbenefit.lowerband` -> `Benefit.lowerband` (parameter `t_range` -> `span`); `factorize`, `redraw` -> `Clusters.factorize`, `Clusters(codes=).redraw`; `diffs`, `band`, `curve`, `stretch` -> `Grid(thresholds=).diffs`, `.band`, `.curve`, `.stretch(positive)`; `columns` -> `Benefit.columns`; `digest` -> `Examiner.digest`
- `ope.evaluate(log, ...)`, `contrast(log, ...)` -> `Bandits.evaluate(...)`, `Bandits.contrast(...)`; `weights`, `unsupported`, `screen` -> `Bandits` methods; `Bandits.rows` removed; the estimator ladder -> registered `Estimator` subclasses `Ipw` (`ipw`), `Snips` (`snips`), `Doubly` (`dr`) with `Estimator.named`; `wald` -> `Influence(values=, clusters=).interval(level)`; `regress` -> `Ridge.fit(...).predict`; `tune` -> `Cutoff.tune`; `Bandits.evaluate(min_propensity=, ess_floor=, eligible_strategy=)` -> `Bandits.evaluate(propensity=, ess=, eligible=)`; `Bandits` and `Estimate` are keyword-only
- `reports.digest`, `hashsums` -> `Folder(path=).digest(name)`, `.hashsums()`; `value`, `fairness` -> `Analysis(layer=).value`, `.fairness`; `plan`, `report` -> `Summary(charter=).plan(rate)`, `.report(...)`
- `rollout.feed`, `centre` -> `Primary(plan=)` and `Guard(plan=, guard=)` (`Metric.feed`, `Metric.centre`); the `Watchdog.prob` attribute -> `Watchdog.allocation`; `Watchdog(alpha_rollback=, prob=)` -> `Watchdog(alpha=, probability=)`; `Journal.digest` is a static method; `Decision` is keyword-only
- the `scmle.decision.constraints` re-exports are removed: import from `cuts`, `rates` or `satisfaction`
- `rates.wilson`, `newcombe` -> `Proportion(count=, total=).wilson(z)`, `.newcombe(other, confidence)`; `RATE_PARTS` -> registered `Rate` subclasses `Selection`, `Sensitivity` (`tpr`), `Fallout` (`fpr`), `Precision` (`ppv`) with `Rate.parts`; `CRITERION_RATES` -> registered `Criterion` subclasses `Demographic`, `Opportunity`, `Odds`, `Parity` (`Criterion.rates`, `.positive`, `.adjustable`); `prepared`, `tabulate`, `contrast` -> `Cohort.prepare`, `Cohort.tabulate`, `Cohort.contrast`; `count`, `check` -> `Prevalence.measure(y, groups).count()`, `.check(constraints, alpha)`
- `cuts.align(..., positive=)` -> `Criterion.align` on `Demographic` or `Opportunity`; `sweep`, `equalize`, `frontier` -> `Thresholds.sweep`, `.equalize`, `.frontier`; `toll` -> `Toll.measure`; `Thresholds` is keyword-only
- `satisfaction.satisfy`, `resample`, `screen`, `conclude` -> `Satisfaction.satisfy`, `.resample`, `.screen`, `.conclude`; `spread`, `bound` -> `Totals.spread`, `Totals(matrix=).bound`; `Satisfaction` is keyword-only
- `anytime.Upper.reflect`, `order` and `Lower.reflect`, `order` -> the `anytime.Direction` subclasses `Greater` and `Less` (`Direction.of(name)`, `anytime.GREATER`, `anytime.LESS`), which `Upper`, `Lower`, `sequential_tests.Betting` and `Mixture` hold; saved monitors keep the `greater` and `less` key
- `threshold.breakeven(c_fp, c_fn)` -> `Threshold.breakeven(alarm, miss)`; `pair`, `crossfit(p, y, seed)` -> `Sample.pair(p, y)`, `.crossfit(seed)`; `hosmer` -> `Calibration.hosmer`; `calibrator` -> `Recalibrator.fit`; `span(p, y, rule, model)` -> `rule.span(p, y, model)`; `bound`, `operate`, `fingerprint` -> `Thresholding.bound`, `.operate`, `.fingerprint`; `freeze`, `choose` -> `Chooser(fitted=, charter=, seed=).freeze`, `.choose`; `PATHS` removed; `Threshold`, `Recalibrator`, `Calibration` and `Thresholding` are keyword-only

### `scmle.assurance.custody`

- `carve.derive`, `restrict`, `validate`, `divide` -> `Carve.derive`, `.restrict`, `.validate`, `.divide`; `pipeline.forgo` -> `Carve.forgo`; `link` -> `Forest.link`; `unitize`, `pick`, `enclose`, `stratify` -> `Units.label`, `.pick`, `.enclose`, `.stratify`; `choose`, `quarantine`, `block` -> `Times.choose`, `.quarantine`, `.block`; `autocorrelation`, `acf` -> `Dependence.autocorrelation`, `Dependence.embargo`
- `journal.digest`, `seal` -> `Sealer.digest`, `Sealer.seal`; `store` -> `Counter.store`; `Counter.mark` -> `Sealer.counter`; `Journal.__init__`, `locate`, `refuse` -> the `journal.Chain` base of `Journal`; `journal.Custodian` -> `custodian.Custodian` (its second parameter is `book`); new `Counter.reserve` and `Counter.reserved` for the first append's count-0 reservation
- `manifest.ids` -> `Manifest.rowids`; `manifest.restore` and the v1 split-manifest reader are removed: a v1 manifest is refused
- `merkle.canonical`, `tagged` -> `Cell.render`, `Cell.tag`; `combine`, `fold` -> `Tree.combine`, `Tree.fold`; `fingerprints`, `merkleize` -> `Tree.leaves`, `Tree.root`
- `pipeline.scarce`, `complete`, `gap` -> `Development.scarce`, `.complete`, `.gap`; `assess`, `embargo`, `attempt`, `sequester`, `restrict`, `finish` -> `Sealing.assess`, `.embargo`, `.attempt`, `.sequester`, `.restrict`, `.finish`
- `sealed.digest` -> `Locker.digest`; `hashed`, `authenticate` -> `sealed.Journal.hashed`, `.authenticate`
- `vault.serve`, `main` -> `Worker.attach().serve()`

### `scmle.assurance.admissibility`

- `asof.recall`, `disagree`, `convert` -> `Changelog.recall`, `.disagree`, `Changelog.seconds`; `agrees`, `classify` -> `Status.agrees`, `.classify`; `asof.Audit` is deleted
- `attestations.load`, `apply` -> `Affidavit.load`, `Applied.apply`
- `dag.successors`, `ancestry`, `reach`, `separated` and `Dag.parents`, `children`, `ancestors`, `descendants`, `require` -> the `dag.Graph` base of `Dag`; `scmle.causal.claim.unseal` -> `Dag.unseal`
- `independence.residuals`, `correlate`, `nominal`, `test`, `fisher_z`, `stratified_chi2` -> `Independence.residuals`, `.correlate`, `.nominal`, `.test`, `.fisher`, `.stratified`; `entail` -> `Statement.entail`; `falsify`, `describe` -> `Falsification.falsify`, `.describe`
- the `leakage` package functions `probe`, `condition`, `assess`, `scan`, `adjudication`, `fingerprint` -> `skill.Skill.probe`, `conditional.Conditional.condition`, `assessment.Assessment.assess`, `assessment.Assessments.scan`, `settings.Config.adjudicate`, `settings.Config.fingerprint`; `conditional.stratify`, `scramble` -> `Conditional.stratify`, `.scramble`; `fitting.design`, `crossfit`, `rescore`, `hedge`, `measure`, `significance` -> `Fitting.design`, `.crossfit`, `.rescore`, `.hedge`, `.measure`, `.significance`; `fitting.permute`, `carve` -> `Blocks.permute`, `.carve`; the task-kind ladders `vectorize`, `predict`, `auc`, `predictiveness`, `sufficient`, `missingness.bucket` -> the `leakage.kinds.Target` subclasses (`Target.named(task)`: `.vectorize`, `.predict`, `.skill`, `.sufficient`, `.bucket`, `Categorical.auc`); `missingness.associate`, `test` -> `Missingness.associate`, `.test`; `skill.decide`, `summarize` -> `Skill.decide`, `.summarize`; the `Config` validation messages name the current fields (`skill`, `ceiling`, `minimum`, `strata`, `seed`)
- `plants.plant`, `copy`, `names`, `table` -> `Plants.plant`, `.copy`, `.names`, `.table`
- `provenance.parse`, `undeclared` -> `Attestation.parse`, `Pedigree.undeclared`
- `qualify.load` -> `Shelf.load`; `screened`, `waiver`, `diagnose` -> `Diagnosis.screened`, `.waiver`, `.diagnose`; `judge`, `probe` -> `Causation.judge`, `.probe`; `admit` -> `Sample.admit`; `vouch`, `predict` -> `Prediction.vouch`, `.predict`; `run` -> `Qualification.run`
- `reconciliation.settle`, `reconcile` -> `Item.settle`, `Reconciliation.reconcile`
- `rules.diagnose`, `forecastable`, `trace`, `adjudicate` -> `Rule.diagnose`, `.forecastable`, `.trace`, `.adjudicate` (`clock` and `authority` are folded into `Rule.trace` and `Rule.adjudicate`); `build` -> `Admissibility.build`

### `scmle.assurance.admissibility.screen`

- the `screen` package no longer re-exports anything: import every name from the module that defines it; `screen.vet`, `probe`, `evidence`, `fingerprint` -> `vetting.Vetting.vet`, `.probe`, `.evidence`, `.fingerprint`; `stamp`, `dated_digest` -> `vetting.Lateness.stamp`, `Lateness.digest`; `scan`, `screen` -> `scanner.Scanner.scan`, `Scanner.screen`; `Scanner.permute` -> `report.Trial.permute`
- `fitting.Problem` -> `outcome.Problem` with the registered kinds `outcome.Classes` and `outcome.Values` (`quantify`, `reach`, `predict`, `replicate`, `enough`, `encode`, `spell`); `planning.Account.bounded` -> `Problem.bounded`; `records.Encodings.outcomes` -> `Problem.outcomes`
- `hypotheses.Pending` and its mechanism ladder -> `mechanisms.Pending`, one subclass per mechanism, and `mechanisms.Echo` (`forecast`, `reflect`, `hedge`); `members`, `sift`, `tested`, `caps`, `floor` -> `Pending` methods; `gauge`, `rate`, `rival`, `best`, `reading` -> `hypotheses.Skill` methods; `propose`, `hypothesize` -> `Proposal.propose`, `.hypothesize`
- `workload.Workload` is deleted: `Workload.measure` -> `planning.Scope.measure`
- `association.chisquare`, `cramer`, `resample` -> `Missing.chisquare`, `.cramer`, `.resample`; `purge`, `assay`, `dominance` -> `Recorded.purge`, `.assay`, `.dominance`
- `fitting.basis`, `indicators`, `spelled`, `line`, `words` -> `Column` methods; `stratify`, `permute` -> `Strata.assign`, `Strata.permute`; `fit`, `concordance`, `aucs` -> `Folds` methods; `temper`, `margin` -> `Bootstrap.temper`, `.margin`
- `ordering.floor`, `arrange`, `restrict`, `narrow` -> `Orders` methods (`records.narrow` and `RADIX` are removed in favour of `Orders.narrow`); `shares`, `sweep`, `count`, `label` -> `Ranks` methods
- `pairing.survey`, `peak` -> `Orbit.survey`, `.peak`; `permutation.resamples`, `draw` -> `Permutations.resamples`, `.draw`
- `planning.subsample` -> `Subsample.draw`; `load`, `bundled` -> `Certificates(path).load`, `Certificates.bundled` (`path` defaults to None, the shipped file); `decline`, `confine` -> `Demand.decline`, `.confine`; `arrange`, `admit`, `forgo`, `ready`, `foresee` -> `Scope(...).arrange(group, time)`, `.admit`, `.forgo`, `.ready`, `.foresee`; `kinds`, `ways`, `uncapped`, `ahead`, `foreweigh`, `reckon`, `ration` -> `Account` methods (`ration` takes the trial and the refusal); `disclose` -> `Probe(...).disclose(report)`; `bound` -> `Shape(rows=, columns=, classes=).bound()`; `Demand` is keyword-only
- `records.keys`, `duplication`, `enumerated`, `numbers`, `fingerprint` -> `Table(frame, names)` methods; `candidates`, `assess`, `encodings` -> `Encodings.candidates`, `.assess`, `.propose(cfg)`; `runs`, `groupings` -> `Grouping.runs(skip)`, `.groups(index)`; `precision`, `judge` -> `Mean.precision`, `Mean.judge(cfg)`; `excess`, `exact` -> `Counts.excess(rows)`, `.exact(c)`; `dated`, `declared` -> `Declarations.dated(cutoff)`, `.declared(known)`
- `report.pose`, `abstain`, `halt`, `exceed`, `throttle` -> `Refusal(cfg, gates)` methods; `tally`, `conclude`, `weigh`, `settle`, `omit`, `faint` -> `Trial` methods; `Finding` and `Screen` are keyword-only
- `settings.family` and `settings.Target` -> `leakage.kinds.Target.named(task).family(classes, MAX_CERTIFIED_CLASSES)`; `allowance`, `share` -> `Budget(seconds).allowance`, `.share`; `cost`, `tying`, `weighing` -> `Cost(rows).scan`, `.ties`, `.settling`; `prepare`, `undercut` -> `Cost.prepare`, `Cost.undercut`
- `spelling.write`, `recode`, `spellable` -> `Spelling.write`, `Spelling(lookup).recode`, `.spellable`, with `Spelling.classes(labels)`

### `scmle.assurance.robustness`

- `coverage.shares`, `represent` -> `Cell.shares`, `Cell.represent`
- `forward.evaluate`, `verdict` -> `Finding.evaluate`, `.verdict` (and the new `Finding.undefined`); `check`, `skipped` -> `Forward.check`, `Forward.skip`; `Finding.effect_x`, `effect_f` -> `observed`, `forward` (stored keys unchanged)
- `html_report.esc`, `curve`, `section`, `depict`, `render` -> `Page` methods
- `multiverse.digest` -> `Specification.digest`; `universe`, `fingerprint`, `downgrade` -> `Grid` methods; `sweep` -> `Sweep.run`
- `periods.count`, `order`, `unverifiable`, `adjust`, `check`, `assess` -> `Periods` methods
- `prefilter.shifts`, `gather` -> `Prefilter.shifts`, `.gather`
- `qualify.authorize`, `triage`, `examine`, `compare`, `represent`, `run` -> `qualify.Stage` methods
- `report.stability_report`, `conform` -> `report.Stability(...).encode()`, `Stability.check`; `report.report`, `validate`, `periodic` -> `report.Shift(...).encode()`, `Shift.check`, `Shift.periodic`; `require` -> `Document.require`
- `shift.c2st`, `distinguish` -> the `Comparison` subclasses `shift.Classifier` and `shift.Kernel`; `rank`, `decide`, `align`, `fingerprint` -> `Comparison` methods; `delong`, `pool`, `holdout`, `shuffle` -> `Classifier` methods; `embed`, `sigma`, `gaussian`, `mmds`, `permute` -> `Kernel` methods; `assess`, `unverifiable` -> `Shift.assess`, `Shift.unverifiable`
- `stability.assessment.assess`, `judge`, `certify`, `fingerprint`, `adjudication` -> `Assessment.run`, `.judge`, `.certify`, `.fingerprint`, `.adjudication`
- `stability.estimation.actionable` -> `Step.actionable`; the inclusion, outlier and imputation ladders -> the registered `Step` families `Inclusion` (`Whole`, `First`, `Second`), `Outlier` (`Retain`, `Winsorize`, `Fence`) and `Imputation` (`Median`, `Mean`, `Zero`, `Complete`); `prepare`, `rankcorr`, `resample`, `estimate` -> `Pair` methods (`Pair.whole(feature, target)`); `verdict`, `attribution` -> `Estimates` methods; a specification naming no implemented option now raises `InputError`
- `stability.permutation.specify`, `summarize` -> `Curve.specify`, `Curve.summarize`; the `stability` package exports `Estimates`, `Pair`, `Step`, `Imputation`, `Outlier` and `Inclusion` instead of the functions

### `scmle.assurance.ingest`

- `asof_view.convert`, `stamp` -> `Times.days`, `Times.stamp`; `weakest` -> `Timing.weakest`; `TIER_ORDER` removed; the mode ladder -> `Timing.build(mode=...)` with the `Transaction`, `Delay` and `Unversioned` subclasses
- `declared.sha` -> `Check.sha`; `locate`, `reconcile`, `query`, `compare`, `survey` -> `Frames` methods; `require` -> `Report.require`
- `entities.compare`, `resolve` -> `Resolver.compare`, `.resolve`; `blocking.pairing` -> `Blocking.pairs`; `fitting.em`, `components` -> `Model.fit`, `Forest.components`; `resolution.isolate`, `grade` -> `Resolution.isolate`, `Quality.grade`; `sampling.stratify`, `appraise`, `calibrate`, `weakest` -> `Sample` methods; `infer`, `cutoffs` -> `Estimate.infer`, `.cutoffs`; `similarity.normalize`, `jaro`, `jarowinkler`, `soundex` -> `Text` methods; `Scan.eps_key` -> `Scan.tolerance`
- `grain.stem`, `tokenize`, `grains`, `align` -> `Unit` methods; `identifying` -> `Scan.identifying`; `measure`, `feasible`, `sweep`, `layer`, `levels`, `keysearch` -> `Lattice.measure`, `.feasible`, `.sweep`, `.layer`, `.levels`, `.search`; `shrink`, `judge` -> `Verdict.shrink`, `.judge`
- `joins.corroborated` -> `grain.Unit.corroborated`; `contained`, `count`, `match` -> `Probe` methods; `couple`, `discover`, `measure`, `overlap` -> `Discovery` methods; `arbitrate`, `paths` -> `Joins.arbitrate`, `.paths`; `plan.Config.declarations` -> `joins.Reference.decode`
- `plan.persist` -> `Plan.persist`; `plan.opener` is deleted: use `stores.Store.opener`
- `profile.quote`, `quoting`, `statement` -> `Sql` methods; `classify` -> `Aggregates.classify`; `survey` -> `Census.survey`; `inventory` -> `Catalog.inventory`; `untorn`, `slurp`, `deterministic` -> `Reading` methods
- `reconcile.crosscheck`, `fingerprint`, `authority`, `blocks` -> `Report` methods
- `synthesize.evaluation.outcomes` -> `Context.outcomes`; the `fold` and `aggregate` kind ladders -> registered `evaluation.Primitive` subclasses (`Primitive.named`, `.fold`); `slope` -> `Slope.regress`; `evaluate` -> `grammar.Feature.evaluate` and `Nested.evaluate`
- `synthesize.grammar.caption`, `describe` -> `Feature.caption`, `.describe`; `sift` -> `Source.sift`; `roll`, `nest`, `propose` -> `Grammar` methods; the primitive constants (`COUNT` to `SLOPE`, `PRIMITIVES`, `VALUE_FREE`, `NUMERIC_ONLY`) -> the registered `evaluation.Primitive` subclasses
- `synthesize.selection.fingerprint`, `synthesize`, `lineage`, `enlist`, `plurality` -> `Selection` methods; the `synthesize` package re-exports are removed

### `scmle.causal`

- `claim.unseal` -> `scmle.assurance.admissibility.dag.Dag.unseal`; `registration` -> `Claim.commitment`; `credit` -> `Claim.credit`; `rig` -> `Claim.identified` then `Claim.docket` (keywords `target_name`, `dag_report`, `charter_hash`, `signing_key` -> `column`, `checks`, `scope`, `key`); `jsonable` -> `Runner.jsonable`; `CLAIM_ID`, `CLAIM_FILE` -> `IDENTIFIER`, `FILE`
- `identification.aipw.spawn` -> `Learner.named(name, seed)` (`Linear`, `Boosted`); `prefit`, `estimate`, `binary` -> `Nuisances.fit`, `.estimate`, `.binary`; `scores` -> `Estimand.score` (`Ate`, `Att`); `imbalance`, `propensities` -> `Overlap.imbalance`, `Overlap.report` (which also computes the Kish size `kish` returned); `contrast` -> `Difference.contrast`
- `identification.attest.load`, `apply` -> `Attestation.load`, `Applied.apply`; `select.verify` -> `attest.Attestation.verify`
- `identification.battery.wald`, `correct`, `replicate` -> `Test.wald`, `Battery.correct`, `Replication.replicate`
- `identification.certified.checksum`, `certificated` -> `Certificates.checksum`, `Certificates().passed` (`path` defaults to None, the shipped file); `fingerprint`, `gate` -> `Gate.fingerprint`, `Gate.decide`
- `identification.did.widen`, `arms`, `aggregate`, `cohorts`, `study` -> `Panel` methods; `pretest`, `pretrend` -> `Study` methods
- `identification.iv.residualise`, `exclude` -> `Estimate.residualise`, `Estimate.bias`; `anderson_rubin` -> `Region.invert` (`Bounded`, `Complement`, `Line`); `Estimate.excludes` -> `Estimate.region().excludes`
- `identification.overid.prepare`, `abstain`, `result`, `estimate`, `sargan`, `hansen` -> `Instruments` methods
- `identification.rd.polyfit` -> `Fit.polyfit`; `crossvalidate`, `discontinuity`, `choose`, `falsify` -> `Cutoff` methods
- `identification.run.analysis.identify`, `design`, `diagnose`, `alphas` -> `Identification.identify`, `.design`, `.diagnose`, `.levels`; `fragility`, `caveats`, `falsify`, `grade`, `chronicle`, `confirm` -> `Trial.fragility`, `.caveats`, `.refute`, `.grade`, `.chronicle`, `.confirm`; `ADAPTERS` -> the `estimator.Estimator.strategies` registry (`class X(Estimator, strategy=...)`), with `Estimator.caveats` and `Estimator.checked` overridden on `Backdoor`
- `identification.run.documents.digest`, `refuse`, `assemble`, `arbitrate` -> `Outcome` methods; `estimator.waldify` -> `Est.waldify`; `strata.replication`, `examine`, `stratify`, `certify` -> `Strata.replicate`, `.examine`, `.stratify`, `.certify`
- `identification.select.judge` -> `Method.judge` (overridden on `Backdoor`); `select`, `refusal` -> `Plan.select`, `Plan.refusal`
- `identification.sensitivity.evalue`, `evalues`, `convert` -> `Ratio` methods; `regress`, `rsquared`, `rvalue`, `ceiling`, `robustify`, `calibrate` -> `Regression.fit`, `.rsquared`, `.rvalue`, `.ceiling`, `.robustify`, `.calibrate`; `assess` and the benchmark ladder -> `Sensitivity.assess` with the `Fixed` and `Strongest` bounds
- `identification.synth.weigh` -> `Simplex.weigh`; `gauge` -> `Panel.gauge`; `quorum`, `estimate` -> `synth.Estimate.quorum`, `Estimate.fit`; `widen` -> `did.Panel.widen`
- `identification.tier.assess`, `shortfalls`, `diagnose` -> `Inputs` methods; `decide` -> `Assignment.decide`

### `scmle.monitoring`

- `abtest.tally` -> `Arm.tally` (the task parameter is `conduct: behaviour.Behaviour`), with `Arm.gains`; `compare` -> `Comparison.compare`
- the task-kind ladders of `shadow.Understudy`, `events.Journal.chronicle`, `monitor.Watcher.infer` and `abtest.Arm.tally` -> the `behaviour.Behaviour` classes registered per task (`Binary`, `Multiclass`, `Regression`)
- `champion.rate` -> `Referee.rate`
- `events.moment`, `fingerprint` and `Journal.sidecar`, `log`, `purge`, `prune` -> the `events.Telemetry` base of `Journal`; `unwrap` -> `Journal.unwrap`; `Journal.log(input_fingerprint=, error_category=)` -> `log(digest=, category=)`
- `incidents.identify` -> `slo.Slo.identify`; `digest` -> `Incidents.digest`; `proceed` -> `Incident.proceed`; `incidents.require` and `slo.require` -> `Slo.require`; the `serialized` decorator is removed; the phase ladders -> the `Stage` subclasses `Open`, `Acknowledged`, `Resolved`
- `labels.actionable`, `classify`, `worst` -> `Mechanism` methods; `matured`, `weigh` -> `Estimate` methods, with the `Weighting` subclasses `Unverified`, `Complete`, `Logged`, `Audited`; `randomization` -> `Uniformity.test`; `assessment` -> `Loop(rate, check).verdict`; `circularity` is deleted: run `scmle.assurance.robustness.shift.Kernel`
- `monitor.advise`, `reweigh` -> `Recommendation.advise`, `Watcher.reweigh`; `FeatureDrift` -> `Shift`
- `observability.evaluate`, `parse` -> `Evaluation.evaluate`, `Evaluation.parse`; `slo.parse` is removed; `slo.partition`, `evaluate` -> `Slo.partition`, `Assessment.evaluate`
- `sequential_tests.validate` -> `Betting.validate`; `Betting.e_value`, `Mixture.e_value`, `Comparison.e_value` -> `.evidence`; `spending.Sequence.decide(e_value=)` -> `decide(evidence=)`; `GREATER`, `LESS`, `DIRECTIONS` -> `anytime.GREATER`, `anytime.LESS`, `anytime.Direction.of(name)`; `Betting.sign` -> `Betting.direction.sign`
- `alerts.Pager(allow_insecure_localhost=)` -> `Pager(loopback=)`; the legacy `alert_id` journal read is removed, so a journal written before that key rename is refused

### `scmle.artifacts.claims_audit`

- `claims_audit.verify(run_dir, key)` -> `Audit(run_dir, key=key).verify()`; `inventory`, `inspect`, `enrolled`, `locate` -> `Audit` methods
- `files.admit`, `recall`, `rehydrate`, `read(path)` -> `Claims.admit`, `.recall`, `.rehydrate`, `.read(name)`; `seal.upheld` -> `Claims.upheld`
- `custody.openings`, `collate`, `custodial`, `tampered`, `audit` -> `Custody` methods; `examine(report_path, hash)`, `corroborate` -> `Coverage(folder).examine(hash)`, `.corroborate`
- `seal.authenticate`, `ruled` -> `Charter` methods; `anchor`, `compare`, `crosscheck`, `rederive`, `screen`, `tally` -> `Seal` methods
- `registration.orphaned`, `reconcile`, `reconfirm`, `misnamed`, `check`, `witness` -> `Registration` methods; `attestation.assess`, `vet`, `vouch` -> `Attestation` methods
- the hash-registered claim kinds are `Enrolment` subclasses; `Finding` and `Verification` are keyword-only

### `scmle.governance.deployment_ledger`

- `thumbprint`, `parse` (and `kinds.thumbprint`, `kinds.parse`) -> `grants.Grant.thumbprint`, `Grant.parse`; `Attestation` and `Envelope` `encode`, `create`, `decode`, `verify` -> the shared `Grant` base; `grants.VERSION` -> `Grant.current`
- `kinds.mapped` -> `chain.Ledger.mapped`
- `rules.Oversight`, `rules.Automation` and the kind-to-handler dict -> `rules.State` and the `Rule` subclasses registered per row kind and phase (`Opening`, `Registration`, `Decision`, `Question`, `Timeout`, `Answer`, `Spend`, `Enter`, `Release`, `Issue`, `Use`, `Revocation`, `Intent`, `Application`, `Rejection`, `Tick`, `Experiment`, `Assignment`, `Verdict`)
- `deployment_ledger.spending` is removed: import `scmle.monitoring.spending`

### Defaults

- `scmle.causal.identification.certified.Certificates(path=)`, `scmle.evaluation.task_gate.Gate.load(path=)` and the demo `run`, `prepare` and `rollback` data directory default to None and resolve the shipped file, so a signature never shows the checkout path

## Owner rules (Wave B super-round 6)

### `scmle.pipeline` (core and kinds)

- `scmle.pipeline.ensemble_search` -> `scmle.pipeline.stacking`; `scmle.pipeline.ingest_stage` -> `scmle.pipeline.synthesis`, with entity resolution in `scmle.pipeline.grouping`
- `ingest_stage.recipe(path)`, `run(document, spec, frame, run_dir)`, `synthesis`, `locate`, `hold`, `configure`, `reconcile`, `assemble` -> `synthesis.Recipe.read(path, spec)`, `Recipe(document=, spec=).run(frame, directory)` and the other `Recipe` methods; `role`, `identifier`, `decode`, `read`, `load` -> `synthesis.Entry(record=).role`, `.table`, `.rule`, `.read`, `.load`; `timing`, `reason`, `confirm` -> `synthesis.Agreement`; `deliver` -> `Output.deliver`; `resolve(frame, entity)` -> `grouping.Grouping(entity=).resolve(frame)`
- `fingerprint.ways`, `cost`, `affordable` -> `fingerprint.Shape(rows=, columns=, classes=).ways`, `.cost`, `Shape.affordable(...).rows`; `redundant`, `ordering`, `summarise`, `texts`, `magnitudes`, `absence`, `structure` -> `fingerprint.Table` methods; `contenders`, `crossval`, `gauge` -> `fingerprint.Difficulty` methods (`crossval` returns `Baselines` or `Unavailable`); `tally`, `aim`, `characterise`, `relate`, `imprint(frame, spec, task, plan, column_statistics, duplicate_rows, read_seconds, leakage_flags, total_rows, allowance)` -> `fingerprint.Fingerprint(frame=, spec=, task=, plan=, statistics=).imprint(duplicates, seconds, flags, total, allowance)`
- `pricing.Price.rest`, `declines`, `dismiss`, `gauge`, `noise`, `sift`, `spare` -> methods of `pricing.Price(rows=, columns=, classes=, budget=)`; `Price.estimate`, `point` and `allot` keep their arguments
- `archive.digest`, `saved` -> `archive.Directory.digest`, `Directory.saved`; `engine.Lap` is keyword-only
- `inspection.disqualify` -> `inspection.Inspection.disqualify`; the row checks (`derive`, `count`, `balance`, `dupes`, `screen`) sit on its base `inspection.Findings`; `dupes` and `screen` take `features=` for `feature_columns=`
- `journal.Journal.write_text` -> `Journal.save`
- `kinds.pick(data)` -> `kinds.KINDS.pick(data)` (`KINDS` is a `kinds.Roster`); `kinds.fairnesses`, `advertise`, `preview(model_family=, failure_modes=, evidence_links=)` -> `kinds.Tabular.fairnesses`, `advertise`, `preview(family=, modes=, links=)`
- `kinds.document.paginate`, `gather` -> `document.Document.paginate`, `Document.gather`
- `scmle.pipeline.strategy_search` -> `scmle.pipeline.strategist`; `plain`, `odds` -> `strategist.Strategist.plain`, `Strategist.odds`
- `suite.lineup()`, `panoply()`, `run(inputs, suite, total_seconds, deadline)`, `record`, `gauge` -> `suite.Suite.lineup(total=, deadline=)`, `Suite.panoply(total=, deadline=)`, `Suite(members=, total=, deadline=).run(inputs)` (no default members), `Suite.record`, `Suite.gauge`; `Suite.finish` is new
- `stages.summary.sweep(inputs, lineup, limit, resources, forgo)` -> `summary.Summary.sweep(inputs, plan, resources, forgo)` with `plan` a `suite.Suite`; `stages.surveying.graft` (and `stages.graft`) -> `surveying.Surveying.graft`; `stages.training.starved` -> `training.Training.starved`
- `trials.summarise`, `requirements` -> `trials.Payload.summarise`, `Payload.requirements`; `weigh(payload, ...)`, `crossfit(payload, ...)`, `evaluate(payload)`, `lose(payload, error)`, `supervise(payload)` -> `Payload` methods; `Runner.run(trial_id, model_name, params, fold_count)` -> `Runner.run(trial, model, params, folds)`; `Runner.skip` is removed; `trials.Job`, `trials.Payload`, `training.Search` and `surveying.Portrait` are keyword-only

### `scmle.trail.trace` (tracer)

- `trace.derive(directory, keys)` -> `trace.Derived.read(directory, keys)`; `Derived` and `Finding` are keyword-only (`Finding(kind=, step=, detail=)`)

### `scmle.trail`

- `records.checksum`, `read`, `scan`, `write(path, ...)` -> `records.File(path).checksum()`, `.read()`, `.scan()`, `.write(value)`; `records.OPERATORS` and `compare(value, op, bound)` -> `records.Operator.known` and `Operator.named(op).holds(value, bound)` (one subclass per operator); `lookup`, `resolve(directory, spec, derived)` -> `records.Pointer.parse(spec).follow(document)`, `.resolve(directory, derived)`
- `chain.link`, `inventory`, `sign`, `seal`, `linkage`, `audit`, `rederive`, `verify(directory, keys)` -> methods of `chain.Chain(folder, keys)` (`sign(head, held)` uses the analyst key); `chain.Verification` is keyword-only
- `builder.build(output, run_dir=, framing_dir=, registry_dir=, deployment_dir=, inputs_file=, keys=)` -> `builder.Builder(run=, framing=, registry=, deployment=, inputs=).build(output, keys)`; `builder.collect` -> `Builder.collect`
- `show.render(directory)`, `clip`, `describe` -> `show.Page.read(directory).render()`, `Page.clip`, `Page.describe`
- `inputs.cover`, `sign`, `diagnose`, `lack`, `lint(record, ...)` -> methods of `inputs.Inputs(record=)`
- `outcomes.optimise(costs)`, `track(feed, costs, expectation, minimum_cases)` -> `outcomes.Costs(cells=costs).optimise()`, `.track(feed, expectation, minimum)`; `outcomes.interval(values)` -> `outcomes.Interval.estimate(values)` (`mean`, `low`, `high`)
- `reports.stamp`, `exploratory(directory)`, `experiments(directory)`, `bar`, `entry` -> `reports.Reporter.stamp`, `Reporter(directory=).exploratory()`, `.experiments()`, `.bar`, `.trials()`
- `origin.trace(bundle, ...)` -> `origin.Report.trace(bundle, ...)`; `origin.load(bundle)`, `inspect` -> `origin.Bundle(path=).manifest()`, `.inspect(manifest, key)`; `origin.git(repository, ...)`, `source()` -> `origin.Repository(path=).git(...)`, `Repository.running()`; `origin.normalize` -> `origin.Environment.normalize`; `origin.checksum` -> `records.File(path).checksum()`; `Records`, `Check` and `Report` are keyword-only; `Report.dump` -> `Report.encode`
- `replica.rebuild(bundle, ...)` -> `replica.Rebuilt.rebuild(bundle, ...)`; `execute`, `requirements`, `interpreter`, `checkout(commit, repository, target)`, `provision(manifest, directory, repository)`, `threads`, `retrain` -> methods of `replica.Replica(manifest=)` (`checkout(repository, target)` takes the manifest's commit; `threads(key)` also sets the signing key); `replica.members(bundle, manifest)`, `compare(original, rebuilt, names)` -> `origin.Bundle(path=).members(manifest)`, `.compare(rebuilt, names)`; `replica.stage(report, uri, workspace)` -> `origin.Report.stage(uri, workspace)`; `metrics(run)`, `gap(first, second)` -> `replica.Metrics.read(run)`, `Metrics(values=).gap(other)`; `replica.digest` is removed; `Rebuilt` is keyword-only; `Rebuilt.dump` -> `Rebuilt.encode`
- `python -m scmle.trail`: `__main__.main` -> `__main__.Command.main`, with one `Action` subclass per subcommand (`Trace`, `Rebuild`)

### `scmle.rehearsal.local_faults`

- `interruptions.unreachable` (and `local_faults.unreachable`) -> `interruptions.Interruptions.unreachable`
- `resources.cap`, `resources.ration` (and `local_faults.cap`, `local_faults.ration`) -> `resources.Resources.cap`, `Resources.ration`
- `workspace.Workspace.artifact(evidence_type=)` -> `artifact(kind=)`

### `scmle.governance` (never list, registry, review, reliability)

- `never_list.ITEM_NUMBER[action]` -> `never_list.Forbidden.number`
- `registry.Sanction(decision="approved")`, `review.Recomputation(kind="metric")` and `review.Signoff(decision="approved")` now refuse text with `KindError`; pass the enum, or rebuild a stored record with `decode`
- `reliability.Harness.write(path, content)` is removed -> `durability.disk.write(path, content)`
- `review.Signoff.decode` no longer defaults a missing `claims`; the record must carry it
- `never_list.Guard.require(proposed_default=)`, `Guard.perform(proposed_default=)` -> `fallback=` (the ledger key stays `proposed_default`)
- `loop.memory.Memory.restore` refuses a `loop_state.json` whose `version` is not `terms.STATE_VERSION` with `ArtifactError`

### Pipeline group follow-ups

- `preparers.{audio.Audio,document.Document,graph.Graph,image.Image,video.Footage}.curate` are removed -> the default `prepared.Preparer.curate`, which returns `self.dataset.curate()`; `curate` is no longer abstract on `Preparer`
- `rows.Cohorts.strip` no longer tests for `lockbox.Resident` -> `splitters.Lockbox.drop(columns)` (a copy without the columns on `Resident`, the lock itself elsewhere)
- `planning.Blueprint.locate(record)` -> `capabilities.Coordinate.decode(record)`
- `scoring.Appraisal.anchor` -> `summary.Summary.anchor`; `scoring.MATRIX_DIMENSIONS` -> `summary.MATRIX`
- `summary.Remote` is removed and `summary.Summary.sweep` -> `summary.Served.sweep`: `Served` is a `suite.Suite` whose `compute` (the new `Suite.compute` hook `Suite.run` calls per member) runs in the served process
- `local_faults.Executor.execute` dispatches through `workspace.Workspace.handlers`, which each scenario class fills from its `handles` when it is defined
- `trail.trace.evidence.Evidence.observe` reads `outcomes.Status.read(tracking).problems()`; the statuses are `outcomes.Within`, `Above`, `Below`, `Insufficient` and `Absent`
- `python -m scmle.governance ADDRESS` (the test-set vault worker) -> `python -m scmle.assurance.custody ADDRESS`
- `synthesis.Agreement.timing(view)` -> `view.rule.declare(view)` (`asof_view.Timing.declare`, overridden by `Transaction` and `Unversioned`); `synthesis.Agreement.reason(feature, tables)` -> `feature.obstacle(synthesis.PRIMITIVES, tables)` (`grammar.Feature.obstacle`, overridden by `Nested`)

### `scmle.governance` (attestation, escalation, keyring, ledger, loop)

- `attestation.checksum`, `mandatory` -> `attestation.Attestation.checksum`, `Attestation.mandatory`
- `escalation.binomial` -> `Step.binomial`; `temper`, `space`, `probe` -> `Calibration.temper`, `.space`, `.probe`; `select` -> `Threshold.select`; `sweep` -> `Curve.sweep`; `adjudicate` -> `Comparison.adjudicate`; `ambiguity`, `route` -> `Routing.ambiguity`, `Routing.route`
- `keyring.parse`, `require` -> `keyring.Credential.parse`, `Credential.require`; a `Credential` state given as text raises `KindError`
- `ledger.access(split, trials)`, `compose`, `distill`, `itemize` -> `ledger.Access(split=, trials=)` with `.observe()`, `.compose()`, `.itemize()`, `.evaluated()` and `Access.distill`
- the `scmle.governance.loop` re-export facade is removed: import each loop module (`loop.alarms`, `loop.memory`, `loop.terms`, ...) directly; `alarms.Alarms.breach` is new
- `loop.terms.VERSION` -> `terms.Preregistration.current`; `terms.amend` -> `Preregistration.amended`; `terms.jsonify` -> `loop.memory.Memory.jsonify`
- `loop.warrant.examine`, `fingerprint`, `refusal` -> `warrant.Retraining.examine`, `.fingerprint`, `.refusal`
- `model_card.caveat` -> `model_card.Card.caveat`
- `never_list.interrogate` -> `never_list.Forbidden.question`
- `registry.Sanction.load` -> `Sanction.decode`; `registry.identify` -> `registry.Store.identify`
- `reliability.Harness.write` is removed (see above); `Harness.check` is new
- `review.enforce`, `separation` -> `review.Signoff.enforce`, `Signoff.separation`; `review.require`, `vet` -> `review.Recomputation.require`, `Recomputation.vet`
- `sbom.build`, `catalogue`, `componentize`, `timestamp` -> methods of `sbom.Sbom`

### `scmle.security`

- `tokens.Principal`, `tokens.Verifier` -> `scmle.security.jwt.Principal`, `jwt.Verifier`; `tokens.DEFAULT_LEEWAY_SECONDS`, `MAX_TOKEN_BYTES`, `TOKEN_PARTS` -> `jwt.LEEWAY`, `jwt.LIMIT`, `jwt.PARTS`
- `tokens.sign(secret, kid, claims)` -> `tokens.Symmetric(kid=, secret=).sign(claims)`; the key-algorithm ladder -> the `tokens.Key` subclasses (`Symmetric`, `Rsa`) registered through `__init_subclass__`, with `Key.check`, `.material`, `.verify`; `tokens.pack`, `unbase`, `unpack` -> `tokens.Segment.pack`, `Segment(text).decode()`, `Segment(text).number()`; `tokens.coerce` -> `tokens.Key.instant`; `tokens.quantify`, `collect` -> `jwt.Claims.number`, `jwt.Claims.scopes`
- `remote.retrieve(url, allow_http=)`, `discover(issuer, allow_http=)` -> `remote.Fetcher()(url, http=)`, `Fetcher().discover(issuer, http=)`; `remote.revoked` -> `tokens.Revocations.decode`; `remote.LOGGER` -> `remote.logger`
- `access.assemble` -> `access.Gateway.assemble`; `access.insist(host, gateway)`, `local` -> `access.Address(host=).insist(gateway)`, `Address.local`; `access.SAFE_CATEGORIES`, `SAFE_MESSAGES` -> the `access.DeniedError` subclasses `UnauthenticatedError`, `ForbiddenError` and `ThrottledError`, each with its own `message`, category and `headers`
- `leaks.Reader`, `Archive`, `Database`, `Envelope`, `Parquet`, `Stream`, `DEPTH`, `LIMIT`, `ENVELOPE`, `blobs` -> `scmle.security.containers` (`Stream` split into `Zlib`, `Gzip`, `Bzip`, `Xz`; `Reader.blobs`)
- `leaks.probes(frame, ...)`, `cells`, `strings`, `declared`, `environment` -> `leaks.Frame(frame).probes(...)`, `.cells`, `.strings`, `Frame.declared`, `Frame.environment`; `leaks.scan`, `search`, `main` -> `leaks.Report.scan`, `.search`, `Report.main`; `leaks.precise`, `long` -> `leaks.Real.precise`, `leaks.Integer.long`; `leaks.Probe` is keyword-only, with the numeric probes as `Integer` and `Real`
- `deserialisation.scan(root)`, `main`, `source`, `parameters`, `argument` -> `deserialisation.Package(root).sites()`, `Package.main`, `.source`, `.parameters`, `.argument`; `binds` -> `Module.binds`; `value` -> `Sink.literal`

### `scmle.pipeline` (kinds, preparers, knowledge, orchestrator, planner)

- `kinds.dossier.hashlike`, `normalise` -> `dossier.Signature.hashlike`, `dossier.Curation.normalise`; `dossier.unseal` -> `dossier.Signature.decode`; `prepared.screen` -> `dossier.Curator.screen`
- `kinds.explanation.Witness`, `corroborate`, `explain`, `frame`, `repeat`, `require`, `screen`, `slopes` -> `explanation.Explainer` and its methods
- `kinds.graph.locate`, `moment` -> `graph.Graph.locate`, `graph.Structure.moment`; `kinds.image.steps` -> `image.Image.steps`; `kinds.text.named` -> `text.Text.named`
- `kinds.media.digest`, `near` -> `media.Description.read`, `media.Envelopes.near`
- `kinds.package.fingerprint`, `seal` -> `package.Package.fingerprint`, `Package.seal`; `Package.parse`, `Package.record` -> `Package.decode`, `Package.encode`; `tabulate` -> `prepared.Table.tabulate`
- `kinds.prepared.admit`, `tabulate` -> `prepared.Table.admit`, `Table.tabulate`; `consent`, `drift`, `resolve`, `unavailable`, `vet` -> `prepared.Preparer` static methods
- `kinds.raster.blocks`, `declared`, `span` -> `raster.Raster` methods
- `kinds.rows.unite` -> `rows.Forest(...).unite()` (with `Forest.join`, `Forest.root`); `rows.purge`, `strip` -> `rows.Cohorts.purge`, `Cohorts.strip`; `rows.catalogue` -> `rows.Rows.catalogue`
- `preparers.audio.mute`, `scenario`, `timeline` and `Audio.perturb`, `Audio.silence` -> `audio.Probe` methods
- `preparers.geospatial.axes` -> `Geospatial.axes`
- `preparers.graph.knockouts` -> `Graph.knockouts`; `Graph.neighbourhood` -> `graph.Neighbourhood` (`around`, `links`, `encode`)
- `preparers.raster` helpers (`admit`, `decoding`, `flaws`, `metadata`, `partition`, `regions`, `summary`, `survey`, `Nodata`, `Pixels`, `Survey`) and `Imagery.headers` -> `preparers.tiles` (`Tiles`, `Bands`) and `Imagery.regions`
- `preparers.scoring.anchor`, `rank`, `score` -> `scoring.Scorer` methods
- `preparers.video.frames`, `occlusion` and `Footage.blank` -> `video.Occlusion` (`blank`, `darken`, `slots`) and `video.Blackout`; `video.groups` -> `Footage.groups`
- `knowledge.fingerprint` -> `knowledge.Recommender.fingerprint`; `planner.ruleset` -> `planner.Planner.ruleset`; the planner's re-exports of `rules.Budget` and `Situation` are removed
- `orchestrator.lock`, `confine`, `bind`, `recall`, `enlist`, `declare` -> methods of `orchestrator.Conductor`, the base of `Orchestrator`

### `scmle.pipeline` (core and stages)

- `products.canonize`, `describe`, `digest`, `mask`, `settle`, `untimed` -> `products.Canon.checksum`, `.describe`, `.digest`, `.mask`, `.settle`, `.untimed`; `products.require` -> `products.Product.require`; `Product.apply` no longer falls back to a board without `made`
- `policies.describe` -> `policies.Review.describe`; `recommendations.recommend`, `ruleset` -> `recommendations.Advisor.recommend`, `Advisor.ruleset`; `roster.describe`, `enrol` -> `roster.Roster.describe`, `Roster.enrol`; `services.start` -> `services.Services.start`; `rules.committee`, `outlasts`, `shape`, `window` -> `rules.Situation` methods
- `stages.admission.amend`, `announce`, `attested`, `prune`, `register` and `Admission.qualify` -> `admission.Quarantine` methods; `admission.select` -> `Admission.select`
- `stages.assessment.dispatch`, `pool`, `prepare`, `withhold` -> `assessment.Order` methods; `relabel`, `train` and `Assessment.refit`, `Assessment.ship` -> `assessment.Refitting`; `assessment.stamp` -> `Assessment.stamp`
- `stages.modes.Account.replay` -> the `modes.Row` subclasses (`Opening`, `Open`, `Decision`) registered through `__init_subclass__`
- `stages.cost.foldcost`, `refitcost`, `labelcost`, `affordable`, `late`, `width`, `seal`, `hold`, `halt`, `meter`, `dimensions` -> `cost.Schedule(board=)` methods; `Examination.ration` -> `Schedule.ration()`; `examination.pace(governor, keep)` -> `Schedule(board=).origin(keep=)`; `examination.DIAGNOSTIC_BUDGET_SHARE`, `DIAGNOSTIC_MIN_SECONDS` -> `cost.DIAGNOSTIC_BUDGET_SHARE`, `cost.DIAGNOSTIC_MIN_SECONDS`
- `stages.defaults.seal(board, stage)` -> `defaults.Sealer(stage=).guard(board)`; `sealing`, `enclose` -> `Sealer.kind`, `Sealer.enclose`; `SEALED` -> `Enclosed.made`; `confine`, `transfer`, `sequence` -> `Confined.derive`, `.adopt`, `.enrol`, `Confined.absorb`, `Confined.sequence`
- `stages.pacing.begin` -> `pacing.Watch.begin`; `pacing.now` is removed
- `stages.exploration.governing(...)`, `govern(board, rules)`, `confirmatory` -> `exploration.Choice(...).resolve()`, `Choice.govern(spec, rules)`, `Escrow.confirmatory`
- `stages.diagnosis.recipe` and `Diagnosis.decompose`, `sensitivity`, `revalidate` -> the `diagnosis.Resampling` mixin
- the survival, uplift and multitarget checks of `Labelling.confirm` -> `labelling.Requirement.of(task).check(...)` (`Survival`, `Uplift`, `Multitarget`)
- `stages.documentation.persist(board, store)` -> `persist(store)`
- `stages.planning.observe`, `devise`, `requisition` -> `Planning` methods; `planning.advise` is removed: call `recommendations.Advisor.recommend`; `planning.fingerprint` -> `planning.Blueprint.fingerprint`; `planning.LOGGER`, `releasing.LOGGER`, `screening.LOGGER` -> `logger`
- `stages.scoring.slicers`, `decisional`, `appraise`, `choose` -> `scoring.Appraisal(board=)` methods; `scoring.pin(trial, decision)` -> `selecting.Choice.pin(decision)`
- `stages.selecting.earn` -> `Selection.earn`; `codify` -> `Pick.codify`; `frontier(rows, chosen, sign)` -> `Pick.frontier(rows, chosen, sign).front`; `Selection.announce` -> `Pick.announce`; `Candidate.dominates` and `Candidate.measure` are new
- the stage records (`Intake`, `Resolution`, `Custody`, `Claims`, `Escrow`, `Estimand`, `Diagnostics`, `Part`, `Pseudolabels`, `Remedy`, `Readings`, `Decision`, `Package`, `Partition`, `Robustness`, `Verdict`, `Reserve`, `Screen`, `Choice`, `Blueprint`, `Pick`, `Candidate`) are keyword-only

### Causal, packaging and record types

- `scmle.assurance.charter.causal.Control(kind=...)` -> `causal.Outcome(...)` and `causal.Exposure(...)` (one registered subclass per stored kind; `Control.decode` dispatches on the stored `kind`); `causal.NEGATIVE_CONTROL_KINDS` is removed
- `identification.run.analysis.INTERVAL_GATES`, `DESIGN_GATES`, `BATTERY_GATES`, `SENSITIVITY_GATES` -> `estimator.Estimator.gates` (a `run.estimator.Gates` on each strategy subclass)
- `identification.run.adjustment.Backdoor.caveats` -> `Estimator.unsupported` (with `Estimator.exposure`, `.outcome` and `.negatives`)
- `scmle.deploy.packaging.pin`, `furnish`, `write` -> `packaging.Service.pin`, `.furnish`, `.write`; `Service.catalogue` and `Service.describe` are new

## Owner rules (Wave B super-round 7)

Module-level functions moved onto the classes that own their data and kind
ladders replaced by registered subclasses in the api, operations, runners,
serving, deploy, workflow, rehearsal, erasure and cli packages. The new name
is on its class (`Class.method`), or the full path when it moved to another
module. Records named here became keyword-only. Stored keys are unchanged
unless noted. Nothing keeps an alias: replace the old name to migrate.

### `scmle.cli`

- `cli.main`, `build`, `select`, `report`, `instance`, `load` -> `cli.Registry.main`, `.build`, `.select`, `.report`, `.instance`; `cli.COMMANDS` -> `cli.Registry.commands()`; `cli.LOGGER` -> `logger`; the console script is `scmle.cli:Registry.main`
- the lazy package attributes (`cli.Serve`, `cli.delivery`, ..., `cli.EXTRAS`) are removed: import the command module (`from scmle.cli import delivery`)
- `command.Group` and `command.Action` are new: `loop`, `claims`, `trail`, `charter`, `operate`, `deploy` and `forget` are groups whose actions are classes registered with `class Init(command.Action, group=Loop)`; the action methods (`Loop.init`, `Claims.tabulate`, `Operation.tick`, `Deployment.live`, `Charter.sign`, ...) -> the action classes (`governance.Init`, `governance.Tabulate`, `rollout.Tick`, `rollout.Live`, `intake.Sign`, ...)
- `rollout.Deployment.read` -> `command.Command.secret`; `rollout.Operation.open` -> `rollout.Control.open`; `governance.Trail.keys` -> `governance.Seal.keys`
- `erasure.common`, `key`, `conclude` -> the `erasure.Erasure` base of `Retirement`, `Deletion`, `Dataset` and `Subject` (`configure`, `key`, `execute`)
- `training.parse`, `declarations` -> `training.Builder.parse`, `.declarations`; `constrain`, `govern`, `roles` -> `training.Options(parser).constrain()`, `.govern()`, `.roles()`; `training.announce` -> `training.Estimation.announce`
- `scmle.rehearsal.faults.catalogue` (`SCENARIOS`, `rehearse`) -> `faults.harness.Scenario.registry` and `Scenario.rehearse`; the scenario functions -> `Scenario` subclasses run with `.run()`: `crashes.process`, `resume`, `resilience` -> `crashes.Kill`, `Interruption`, `Continuity` (`crashes.stress` -> `Kill.stress`); `service.restart`, `impersonate`, `rekey`, `bundle`, `reshape` -> `service.Restart`, `Impersonation`, `Rotation`, `Tampering`, `Reshape` (`service.refuse` -> `Reshape.refuse`); `outages.disconnect`, `blackout` -> `outages.Disconnect`, `Blackout`; `release.restore` -> `release.Restore`, and `release.register`, `assemble`, `promote`, `degradation`, `recover`, `withhold` -> `release.Rig` (`Rig.assemble`, `.register`, `.promote(index)`, `.degradation`, `.recover`, `.withhold(index, base)`); `Processes.base()` -> `Processes.serving()` (the `harness.Instance`)
- `faults.harness.records`, `specify`, `invert` -> `harness.Golden().records`, `.specify`, `.invert`; `export`, `corrupt`, `digest` -> `harness.Folder.export(path, spec)`, `Folder.corrupt(target)`, `Folder.digest()` (`Fleet.start` and `Processes.enroll` take a `Folder`); `predict(base)`, `boot`, `failing` -> `Instance.predict()`, `.boot()`, `.failing()` (which returns a `harness.Verdict`; `unready(verdict)` -> `Verdict.unready()`); `interrupt(fleet, ...)` -> `Fleet.interrupt(...)`; `stage`, `provision` -> the `harness.Stage` context manager; `harness.Instance` is keyword-only

### `scmle.operations.continuous`

- `continuous.decide(policy, ...)` -> `Policy.decide(rows, alarm, age, since)` (the hold-back reason is `Policy.withhold`); `Policy(mode="trigger")` -> `continuous.Trigger()` (`Policy.mode` is a class attribute; `Policy.challenger` replaces the mode ladder); `MODES` removed
- `continuous.reassess(specs, ..., min_samples=)`, `check(specs, holdback, promoted, expected_fraction=, ratio_level=, ...)`, `contrast`, `judge`, `balance`, `attribute` -> `continuous.Scorecard(specs=, alpha=, minimum=, resamples=, seed=)` with `.reassess(before, after)`, `.check(kept, promoted, fraction=, level=)`, `.contrast`, `.judge`, `.balance`, `.attribute`; `Evaluation.followup(specs, before, after, **options)` -> `followup(scorecard, before, after)`
- `continuous.reserve(unit_ids, fraction, salt)` -> `continuous.Holdback(fraction=, salt=).reserve(units)`
- `continuous.serialize`, `stamp`, `load` -> `continuous.Dataset(frame=).encode()`, `.stamp()`, `Dataset.load(directory, version)` (which returns a `Dataset`; `Dataset.locate` gives the preserved file's path)
- `Retraining.review(age_days=)` -> `review(age=)`; `Retraining.execute(escalation_id)` -> `execute(escalation)`; `Policy`, `Decision` and `Replacement` are keyword-only

### `scmle.operations` (classify, controller, cost, lifecycle, logs, metrics, notify, recovery, signals)

- `classify.classify(signals)` -> `classify.Classification.classify(signals)`; `classify.notification(classification, incident_id, model_version, artifact_digest, trace_id, sent_at)` -> `Classification.notification(incident, version, digest, trace, sent)`; `classify.caveat` and `classify.RESPONSE` -> the `classify.Reading` subclass of each verdict (`Calm`, `Infrastructure`, `Quality`, `Performance`, `Mixed`, `Indeterminate`) with `.response`, `.severity` and `.caveats`
- `controller.BATCHES`, `LABELS`, `KIND`, `checksum` and `Intake.read`, `batch`, `label`, `run`, `fresh` -> the `controller.Feed` subclasses `Batches` and `Labels` (`Feed.of(kind)`, `.read`, `.give`, `.scan`, `.resume`, `Feed.checksum`); `Intake.reject` and `Intake.apply` take a `Feed`
- `cost.line(usage, rates)` -> `Usage.cost(rates)`; `cost.report(usages, rates)` -> `Rates.report(usages)`
- `lifecycle.bisect` and `HOLDOUT_FRACTION` -> `Cadence.bisect` and `Cadence.holdout`; `lifecycle.fingerprint` -> `Ledger.fingerprint`
- `logs.traceid`, `extract`, `propagate`, `traceheader(trace_id)` -> `logs.Trace.new()`, `Trace.parse`, `Trace.propagate`, `Trace(trace_id).header()`; `logs.scrub` -> `Journal.scrub`
- `metrics.freeze`, `escape`, `stringify(labels, extra)` -> `metrics.Labels.freeze`, `Labels.escape`, `labels.render(extra)`; `metrics.spell(value)` -> `metrics.Sample(value).spell()`; `metrics.forgo`, `residency`, `cpu` and `metrics.resource` -> `metrics.Process` (`metrics.PROCESS.residency()`, `.cpu()`); `metrics.LOGGER` -> `logger`; `Instrumentation.requests()` removed (use `registry.total(Instrumentation.REQUESTS)`)
- `notify.sign(secret, timestamp, body)`, `verify(secret, headers, body, now, tolerance_seconds=)` -> `notify.Signature(secret).sign(timestamp, body)`, `.verify(headers, body, now, tolerance=)`; `notify.courier(timeout_seconds=)` -> `notify.Courier(timeout=)`; `Sender.secret` -> `Sender.signature`; `Notifier.pager`, `.ticket` -> `Notifier.senders`
- `recovery.scale()`, `scaled(seconds)` -> `recovery.Scale.read().factor`, `Scale.read().stretch(seconds)`
- `signals.judge` -> `signals.Signal.judge`; `signals.measure`, `quality(profile, frames, limits, minimum)` -> `Judge.measure`, `Judge.quality(profile, frames)` (the mixin of `Monitor`); `signals.convert(signals, timestamp, labels)` -> `signal.sample(timestamp, labels)` for each signal with a value (a signal without one raises); `signals.misses` -> `Monitor.misses`; the ``max``/``min`` comparison -> `signals.Direction` (`Ceiling`, `Floor`)
- `classify.Classification`, `controller.Limits`, `Tick`, `cost.Rates`, `Usage`, `lifecycle.Cadence`, `Trigger`, `Outcome`, `Verdict`, `notify.Request`, `Delivery`, `recovery.Objective`, `Fault`, `Measurement`, `Outcome`, `respond.Response`, `signals.Signal`, `Window` and `Thresholds` are keyword-only

### Serving follow-ups (`scmle.contracts`, `scmle.serving`, `scmle.deploy`, `scmle.runners`)

- `scmle.contracts.serving.PREDICT_PATHS` -> `serving.ROUTE`; the `/v1/predict` alias removed
- `scmle.serving.server.web.Staging.publish(error)` -> `errors.ScmleError.reason(error)` (with the class attribute `ScmleError.disclosed`)
- `scmle.deploy.release.Evidence.revive`, `scmle.deploy.release_state.records.Records.sanction` -> `scmle.governance.registry.Sanction.decode` (raises `ArtifactError`)
- `scmle.runners.spawn.DEFAULT_WORKLOAD` -> `spawn.WORKLOAD`

### `scmle.api`

- `Definition` and `Project` take keyword arguments only: `Project(data=frame, target="y", task=..., metric=..., budget=...)`
- `project.describe` -> `Definition.describe`; `project.configure` -> `Project.configure`; `Project.cancel`, `Modality.cancel` and `non_tabular.Modeler.cancel` -> the shared `project.Cancellable.cancel` (with `.cancelled`)
- `project.Curator` re-export removed: import `scmle.api.curator.Curator`; `curator.emplace`, `verify(candidate)` -> `Curator.emplace`, `Curator(...).verify(candidate)`; `curator.conform` -> `scmle.contracts.data.provenance.Passport.conform`
- `clustering.cluster`, `evaluate`, `finite`, `read`, `check`, `agree` -> `clustering.Segmentation.fit`, `.evaluate`, `.finite`, `.read`, `.check`, `.agree`
- `estimation.declare`, `encode`, `rebuild`, `decode`, `load`, `refuse` -> `estimation.Declaration` (`.encode`, `.rebuild`, `Declaration.decode`, `.load`, `.refuse`); `fingerprint`, `unwrap`, `restore` -> `estimation.Envelope`; `locate`, `screen`, `trace`, `estimate` -> `estimation.Track` (`Track.of`); `persist`, `bind` -> `estimation.Binding`
- `non_tabular.qualify`, `delimit`, `entitle`, `invariant`, `conform` and `SCOPES` -> the `non_tabular.Boundary` subclasses registered per preparer type (`Text`, `Pixels`, `Signal`, `Nodes`, `Geometry`, `Frames`, `Raster`; `Boundary.of(preparer)`, `.scope`, `.conform`); `Scope` and `Predictor` are keyword-only
- `sequential.tabulate` -> `sequential.Estimation.tabulate`
- `scmle.api.predict` (`load`, `predict`, `score`) is removed: use `Bundle.load(...).predict(...)` or `.score(...)`
- `erasure.erasures.text` -> `erasure.steps.Order.text`; `steps.fingerprint`, `matches` -> `steps.Purge.fingerprint`, `Purge.matches(frame)`; `steps.inventory` -> `Step.inventory`; `Removal.of`, `Custody.of` -> `Step.of(path, **fields)`; `Step.load` -> `Step.decode`; `receipts.Receipt.load` -> `Receipt.decode`
- `erasure.holdings.read`, `identities`, `registration`, `model`, `dossier`, `scan` -> `holdings.Survey.read`, `.identities`, `.registration`, `.model`, `.dossier`, `Survey.scan`; `erasures.Deletion.project`, `COMPANIONS` -> `holdings.Survey.project`, `holdings.COMPANIONS`; `Order`, `Step` and its subclasses, `Receipt` and `Survey` are keyword-only
- `scmle.cli.training.Estimation.announce` -> `scmle.evaluation.parameter_estimation.report.Estimation.announce`

### `scmle.operations.spool`

- `spool.Flush` is keyword-only

### `scmle.runners`

- `local.Process`, `Container`, `Child`, `anchor`, `GRACE`, `TAIL`, `SOURCE`, `ENTRYPOINT`, `DEFAULT_WORKLOAD` and `RUNNERS` -> `scmle.runners.spawn.Process`, `Container`, `Child`, `Process.anchor`, `GRACE`, `TAIL`, `SOURCE`, `ENTRYPOINT`, `WORKLOAD` and `Process.kinds()`; `local.main` -> `local.Command(arguments).run()`; `local.Outcome` removed
- `entrypoint.main`, `mount`, `resolve`, `respec`, `verify` -> `entrypoint.Entrypoint(environ).main()`, `.mount`, `.resolve`, `.respec`, `.launch`
- `project.project`, `execute`, `locate`, `configure`, `summarize` -> `project.Workload` (`__call__`, `.execute`, `.locate`, `.configure`, `.summarize`); the default target stays `scmle.runners.project:project`
- `job.stamp` -> `job.Clock.stamp`; `ledger.MANIFEST_FORMAT` removed; `Runner.spec_key`, `result_key`, `locate` -> `Runner.key(run, name)`
- `checkpoint.checksum`, `damage` -> `checkpoint.Checkpoint.checksum`, `Reading.damage`
- `reproducibility.compare` -> `reproducibility.Tolerances.compare`; `roles.check`, `separate` -> `roles.Identities.check`, `Role.separate`
- `base.Budget`, `Job`, `Manifest`, `Rate`, `Resources`, `reproducibility.Tolerances` and `roles.Role` are keyword-only

### `scmle.serving`

- `runtime.number`, `lingering`, `settings`, `cadence`, `healthcheck` -> `runtime.Settings(environ).number`, `.lingering`, `.service`, `.cadence`, `.healthcheck`; `emit`, `pulse` -> `runtime.Emitter.emit`, `.pulse`; `prime`, `fetch` -> the `runtime.Folder` and `Directory` loaders; `run`, `hold`, `refresh`, `withdraw` -> `runtime.Host.run`, `.hold`, `.refresh`, `.withdraw`
- `modality.Service.probe` and its path ladder -> the `modality.Endpoint` subclasses (`Live`, `Ready`, `Health`, `Schema`, `Missing`); `Service.mint`, `wellformed`, `MAX_REQUEST_ID_LENGTH`, `REQUEST_ID_PATTERN` -> `scmle.inference.guard.Ticket.mint`, `Ticket.wellformed`
- the handler probe ladder -> the `handler.Probe` subclasses (`Live`, `Ready`, `Health`, `Schema`, `Missing`)
- `web.patience`, `publish` -> `web.Service.patience`, `errors.ScmleError.reason`; `web.Service.announce`, `boot`, `reload` -> `web.Staging.announce`, `.boot`, `.reload`; `workers.enlist` -> `workers.Capacity.enlist`; `batch.Batcher.recall` -> `batch.Progress.recall`

### `scmle.deploy`

- `attest.statement`, `envelope`, `authenticate`, `parse` -> `attest.Statement.make`, `.envelope`, `.authenticate`, `Statement.read`; `persist`, `stamp`, `discrepancies`, `bind`, `vouch` -> `attest.Folder.persist`, `.stamp`, `.discrepancies`, `.bind`, `.vouch`; `attest.main` -> `attest.Command.main`
- `base_image.decompose`, `pinned`, `query` -> `base_image.Image.parse`, `.pinned`, `.query`; `origin`, `authorize`, `head` -> `base_image.Client`; `resolve`, `peruse` -> `base_image.Lock.resolve`, `Lock.read`; the action ladder of `main` -> the `base_image.Action` subclasses (`Resolve`, `Check`, `Pinned`, `Argument`) and `base_image.Command.main`
- `context.patterns`, `excluded`, `include`, `scan` -> `context.Context.patterns`, `.excluded`, `.include`, `.scan`; `context.main` -> `context.Command.main`
- `control.confirm`, `expecting` -> `control.Platform.confirm`, `control.Expectation`
- `gate.admit`, `certify` -> `gate.Decision.admit(candidate, key)`, `Decision.certify`; `gate.absences`, `audit`, `fingerprint`, `objections`, `vet`, `veto` -> `gate.Candidate.absences`, `.audit`, `.fingerprint`, `.objections`, `.vet`, `.veto`
- `livetests.bearer`, `prepare`, `probe`, `inspect`, `infer`, `breach`, `check` -> `livetests.Session.bearer`, `.prepare`, `.probe`, `.inspect`, `.infer`, `.breach`, `.check`; `livetests.finish` -> `Check.finish`; `livetests.fetch(base_url, timeout)` -> `livetests.Transport.open(url, timeout)`
- `lockfile.canonical`, `applies`, `transitive`, `render` -> `lockfile.Closure.canonical`, `.applies`, `.resolve`, `.render`
- `mocks.sanitize` -> `mocks.Handler.sanitize`; `deposit`, `download`, `transmit` -> `mocks.Remote(base).deposit`, `.download`, `.transmit`; the service ternary of `main` -> `Collector.build`, `Depot.build`, `Stub.build` and `mocks.Command.main`
- `packaging.scaffold(bundle, destination, pin, signing_key)` -> `packaging.Service.scaffold(bundle, destination, pin, key)`; `arguments`, `recipe`, `build` -> `packaging.Build.arguments`, `.recipe`, `.run`; `packaging.main` -> `packaging.Command.main`
- `parity.goldens`, `read`, `crosscheck` -> `parity.Goldens.load`, `Goldens.read`, `.crosscheck`; `compare` -> `parity.Parity.compare`; `assemble`, `handwrite`, `expect` -> `parity.Model.assemble`, `.handwrite`, `.expect`
- `provenance.checksum(data)`, `identify(manifest)`, `digest(directory)`, `fingerprint(path)` -> `provenance.Digest.of`, `Digest.manifest`, `Digest.directory`, `Digest.file`
- `record.read`, `write` -> `record.Record.read`, `Record.write`; `Record` is keyword-only
- `release.read`, `rebuild`, `triage`, `locate`, `gather` -> `release.Evidence.load`, `Evidence.rebuild`, `Evidence.scan`, `release.Manifest.locate`, `Manifest.read(path).candidate()`; `release.revive` -> `scmle.governance.registry.Sanction.decode`
- `verify.audit`, `inspect`, `refuse` -> `verify.Verified.audit`, `.inspect`, `.refuse`
- `vuln_gate.deserialize`, `advisories`, `parse`, `interpret` -> `vuln_gate.Report` (`Report.parse`, `.detect`, `.interpret`, with the `Trivy` and `Audit` subclasses); `enforce`, `evaluate`, `prune` -> `vuln_gate.Policy.enforce`, `.evaluate`, `.prune` (`Policy.load`); `vuln_gate.main` -> `vuln_gate.Command.main`
- `release_state.halt`, `predecessor` (and `status.halt`, `status.predecessor`) -> `release_state.rollout.Rollout.halt`, `Rollout.predecessor`; `Rollout.present(revision, image_digest)` -> `rollout.Presence(revision=, digest=)`; `release_state.Finding`, `Outcome` and `Reconciliation` are keyword-only
- `control.Polling`, `gate.Candidate`, `Decision`, `Scan`, `livetests.Check`, `Response`, `Target`, `observation.Observation` and `Traffic` are keyword-only

### `scmle.workflow`

- `definition.vet` -> the validated `str` subclass `definition.Name`; `definition.scaffold(..., cost_budget=)` -> `Workflow.scaffold(..., budget=)`; `records.identify(workflow, trigger)` -> `Workflow.identify(trigger)`
- `records.parse`, `distill` -> `records.Records.parse`, `Records.distill`; `executor` no longer re-exports `parse`, `distill`, `identify` or `LOGGER`
- `steps.ledger`, `done` -> `records.Records.ledger`, `Records.done`; `handlers.delegate(runner, build)` -> `handlers.Delegate(runner=, build=)`
- the `backfill` ladder of `Scheduler.tick` -> the `schedule.Catchup` subclasses (`Burst`, `Latest`, `Grace`; `Catchup.of(token)`)
- `Executor(approvers=, tenure=)` keywords; `Step`, `Schedule`, `Workflow`, `Context` and `schedule.Tick` are keyword-only

### `scmle.rehearsal.demo`

- `client.anchor`, `unused`, `launch`, `footprint`, `unready`, `collect`, `drain`, `halt`, `stop` -> `client.Child.anchor`, `Child.unused`, `.launch`, `.footprint`, `.unready`, `.collect`, `.drain`, `.halt`, `.stop`; `post`, `download`, `push`, `retrieve`, `measure`, `serialize`, `settle`, `sync` -> `client.Endpoint(base=).post`, `.download`, `.push`, `.get`, `.measure`, `Endpoint.serialize`, `.settle`, `.sync`; `client.authenticate` -> `Authenticator.install`
- `command.main`, `run`, `verify` -> the `command.Action` subclasses (`Prepare`, `Run`, `Verify`) and `Action.main`
- `fixture.now`, `sanction`, `train` -> `fixture.Fixture.now`, `Fixture().sanction`, `.train`
- `stages.prepare`, `package`, `compare`, `drill`, `rollback` -> `stages.Rehearsal.prepare`, `.package`, `.compare`, `.drill`, `.rollback`; `serve`, `score`, `mirror`, `instrument`, `corroborate`, `reject`, `tamper` -> `stages.Live.serve`, `.score`, `.mirror`, `.instrument`, `.corroborate`, `.reject`, `.tamper`

## Responsible ML configuration (R2)

The keys below are refused with a message naming their replacement; stored
configurations are not migrated, and a configuration of version 1 is
refused (`CONFIG_VERSION` is 2).

### `scmle.contracts.tasks`

- `sections.Parity` -> `equity.Fairness` (`tasks.Fairness`); its `column`, `criterion`, `trigger`, `reduction` and `cost` are removed (`column` -> `sensitive`, `criterion` and `trigger` -> the gate variables `parity` and `opportunity`, `reduction` and `cost` -> the AIF360 `mitigation` and its CM13 cost check); new fields `privileged`, `parity`, `opportunity`, `impact`, `power`
- `fairness.mitigation` values `none`, `reweighing`, `group_thresholds` -> None, `Reweighing` (`tasks.REWEIGHING`), `RejectOptionClassification` (any AIF360 mitigation class name)
- `Dataset.sensitive` (stored `data.sensitive`, long name `sensitive_columns`) -> `Fairness.sensitive` (stored `fairness.sensitive`)
- new section `holistic.Assurance` (`tasks.Assurance`, stored `assurance`) with `extended` (`holistic.Extended`), `gates` (`holistic.Gates`), `optout` and `budget`

### `scmle.api.project` and `scmle.cli`

- `Project(sensitive=...)` -> `Project(fairness=tasks.Fairness(sensitive=...))`; new keyword `assurance`
- `--mitigation {none,reweighing,group_thresholds}` -> `--mitigation NAME` (an AIF360 class name); new flags `--privileged COLUMN=VALUE`, `--extended GROUP=SECONDS`, `--optout GATE=REASON`

## Responsible ML fairness (R2)

Every fairness metric and mitigation AIF360 supports now comes from AIF360;
the in-house rate, threshold-search and reweighing code is deleted, not
kept behind an alias.

### `scmle.evaluation`

- package `evaluation.equity` -> `evaluation.fairness`; probe names `equity_*` -> `fairness_*`
- `adversarial.evasion.Boundary`, `evasion.Zoo`, `evasion.Budget` -> `adversarial.blackbox.Boundary`, `blackbox.Zoo`, `blackbox.Budget` (split along class boundaries; `Boundary` now starts from seeded points through `estimator.Hop.starts`); new `adversarial.hardening.Hardening` (D19), `privacy.entity.Entity` (G9), `privacy.inversion.Inversion` (G11), `privacy.exposure.Exposure` (G16), `privacy.synthetic.Extraction` (G17, probe `verbatim`) and `synthetic.Disclosure` (G18), `explainability.stability.Sensitivity` (H6), `disagreement.Manipulation` (H14) and `explainability.recourse.Manipulable` (H25); `anchors.Searching` gains `rejected` and `engine`; `holistic.probe.CLEAN` is new and `probe.NOISE` (and `assurance.gates.pii`) moves from 0.005 to 0.005465
- `fairness.Fairness`, `fairness.Selection`, `fairness.Bias` (the module `evaluation/fairness.py`) -> removed; its max-minus-min and min-over-max spreads restated AIF360's `statistical_parity_difference` and `disparate_impact`, and the `fairness_*` verdicts (`fairness.audit.Parity`, `Impact`, ...) replace the report
- `fairness.audit.Generalized`, `audit.Missed` -> `fairness.scores.Generalized`, `scores.Missed`
- `fairness.audit.Audit.parity`, `Audit.power`, `Impact.impact`, `Opportunity.opportunity` (class constants) -> properties read from the config's `fairness` section (`fairness.settings.Settings`, defaults `settings.PARITY`, `OPPORTUNITY`, `IMPACT`, `POWER`); `Odds.odds` and `Differential.epsilon` (constants) -> `parity` and log(1 / `impact`); probes take `Audit(declared)` and the new `diagnostics.Diagnostic.configure(sections)`
- `mitigation.Split.read(inputs)`, `reranking.Lists.read(inputs)`, `survival.Cohort.read(inputs, quantile, curves)` -> each takes the declared `privileged` values; `dataset.Coding.read` privileged values are tuples
- `mitigation.Mitigation.judge`, `mitigation.Rate` (`Parity`, `Opportunity`), `mitigation.CRITERIA`, `mitigation.MIN_POSITIVES` (group thresholds) -> removed; the remedy stage runs the AIF360 mitigation `fairness.mitigation` names (`fairness.mitigation.Mitigation.lookup`, `Mitigation.names`)
- `reweighing.Reweighing.weigh` -> `fairness.weights.Weights.weigh` (AIF360's Reweighing); `Reweighing.bins`, `Reweighing.discretise`, `reweighing.MAX_BINS` -> `weights.Bands.count`, `Bands.cut`, `weights.BANDS`
- `fairness.harm.Harm.method` (the class it checks) -> `Harm(chosen)` (the mitigation instance that ran; `method` stays the default)

### `scmle.pipeline.stages`

- `examination.Examination.corroborate` -> removed (no group thresholds to corroborate on the released rows)
- `remedy.Remedy.outfold` -> `remedy.Remedy.bench`; `Remedy.mitigate(board, selected, pipeline, decision)` -> `Remedy.mitigate(board, selected, pipeline)`; the stored mitigation record holds `mitigation`, `probe`, `verdict` and `harm`

### `scmle.decision.constraints`

- `rates.Cohort.tabulate` and `rates.Prevalence.count` read AIF360's counts (`rates.Cohort.metrics`, `rates.Rate.count`); `Rate.parts` stays for the cluster bootstrap

## Responsible ML holistic assessment (R2)

### `scmle.evaluation`

- diagnostic `diagnostics.Reliability` (multiclass) writes `reliability.json`, no longer `calibration.json`, which stays the binary `diagnostics.Calibration` report; a multiclass release diagnostic gate names `reliability`
- `holistic.multiplicity.Multiplicity.review` no longer raises on a family that mixes corrections: it applies the strictest (`multiplicity.STRICTNESS`) and records every declared one in `Family.declared`
- `holistic.matrix.Matrix.place`, `Matrix.settle` -> `matrix.Cell.place`, `Cell.settle(needs, optout, covered=...)`; new `Matrix.record`
- `holistic.gates.Privacy` holds G6 to `bars.Operating` (`probe.MULTIPLE` x the achieved FPR, the probe's own bar); `Identifiers.pii` defaults to `probe.NOISE`; new `Gates.configure(variables, optouts)`, `Gates.waived`, `Differential.beta`
- `privacy.pii.Scan.cells` -> `Scan.size(units)`, derived from `Scan.rate` (`probe.PII`) and `Scan.power`; `Scan.pii` is `probe.NOISE`
- new `holistic.assessment` (`Lineup`, `Assessment.conduct`, `Assessment.reconcile`, `Assessment.layouts`) and `holistic.probe.Stored.reload`, the one model round trip of A7 and H23

## Responsible ML release gates (R2)

The default release gate set (plan/research/ml_testing.md section 3.2)
decides release whenever `problem.criteria` is declared. A release fairness
gate a policy declares is refused, never applied: the default fairness gate
holds AIF360's audited gaps to `fairness.parity`, `fairness.opportunity` and
`fairness.impact`.

### `scmle.evaluation.release`

- `verdict.Verdict.assess(policy, metrics, diagnostics, fairness, index)` -> `Verdict.assess(policy, metrics, diagnostics, index, *, gating=None)`; new `Verdict.assurance` (`gating.Assurance`: the rulings, opt-outs and claims), written under `assurance` in `release_evaluation.json`
- `assessment.Fairness` (`disparities`, `audit`) and `assessment.Assessment.fairness` -> removed; a declared `Criteria.release.fairness` gate reads as a failed blocking `fairness` finding (`Assessment.retire`) and its evidence is no longer cited
- new `gating.Gating` (`configure`, `findings`, `assurance`), `finding.Kind.GATE`, `finding.Finding.interval`, `guard.Holistic`

### `scmle.pipeline.stages`

- `releasing.Releasing.judge` no longer feeds the `fairness` diagnostic to the release policy; it rules the default gates on the holistic assessment in the evaluation record (`releasing.ASSESSMENT`) through `Releasing.gate`, and blocks without one

## Responsible ML model card v3 (R2)

The model card is version 3, filled from the holistic assessment. A card
of another version (or with no version) is refused on read, never
migrated.

### `scmle.governance`

- `model_card.Card.assemble(manifest, profile, bundle, evaluation, model_fingerprint)` -> `Card.assemble(*, manifest, profile, bundle, fingerprint, assessed)`; `assessed` is the run's `holistic.assessment.Assessment` (None states that the release status is unknown)
- `model_card.Card.evaluation` and `Card.resources` -> removed (every number the card states now reconciles with the assessment; the evaluation numbers stay in `evaluation.json`); new `Card.evidence` (`findings.Findings`), written as `sections`, `coverage`, `gates`, `waivers`, `optouts` and `reconciliation`
- `model_card.Card.caveat(release)` -> `Card.caveat(findings.Findings)`; the release limitation comes from the default gates' rulings (`findings.Findings.caveat`), no longer from `release_evaluation`
- new `model_card.Card.decode`, `Card.read`, `Card.reconcile`, `model_card.KEYS`, and the module `findings` (`Entry`, `Row`, `Judgement`, `Findings`, `MEASURED`, `HOMES`, `MOVED`)

### `scmle.pipeline.stages`

- `packaging.Packaging.certify` fills the card from the assessment in the evaluation record (`releasing.ASSESSMENT`) and writes it back with the card reconciliation (N2), which the card gate reads

## Responsible ML wiring, diagnostics and report (R2)

The report diagnostics that the holistic suite now runs as tests are no
longer computed as reports, so no number is computed twice. Old files are
not rewritten; read the new ones.

### Diagnostics files

- `diagnostics/robustness.json` (`robustness.Robustness`) -> `diagnostics/corruption_severity.json` (`stress.corruption.Severity`, I6)
- `diagnostics/adversarial_validation.json` (`shift.Adversary`) -> `diagnostics/drift_domain.json` (`stress.drift.Domain`, I1)
- `diagnostics/fairness.json` (`fairness.Selection`, `fairness.Bias`) -> `diagnostics/fairness_parity.json`, `fairness_impact.json`, `fairness_opportunity.json`, `fairness_odds.json`, `fairness_residual.json` and the other `fairness_*.json` verdicts
- multiclass `diagnostics/calibration.json` -> `diagnostics/reliability.json`
- new `diagnostics/<name>.json` for every holistic test, `diagnostics/assessment.json` (`holistic.assessment.Assessment.encode`) and `diagnostics/attribution.json` (`explainability.suite.Attribution`)

### `scmle.pipeline`

- `suite.Suite.lineup` no longer holds `fairness.Selection`, `fairness.Bias`, `robustness.Robustness` or `shift.Adversary`
- `stages.summary.Summary` (the report diagnostics) -> `summary.Inspection`, with `summary.Summary` its subclass; new `summary.Audit` (`conduct`, `register`, `allowance`, `facts`, `write`), which runs `holistic.assessment.Assessment.conduct` and writes the files above
- `stages.assessment.Exam` gains `audit` (`summary.Audit`); `remedy.Remedy.mitigate` loses its `decision` argument (see the fairness section above)

### `scmle.artifacts`

- new `results.Run.assessment` (the encoded holistic assessment, or None) and the module `coverage` (`Coverage`, `Block` and one block per axis, `ORDER`); `report.html` opens with the coverage matrix, then the axis blocks and the multiplicity summary

### `scmle.explainability`

- new `suite.Attribution` (`pair`, `encode`, `decode`) and `suite.TOP`

### docs

- new pages `docs/EVALUATION.md`, `docs/FAIRNESS.md`, `docs/ROBUSTNESS.md`, `docs/PRIVACY.md`, `docs/EXPLAINABILITY.md`, `docs/CONFIG.md` and `docs/MODEL_CARD.md`

## Responsible ML module splits (R4)

Three modules over the 800-line limit were split along a class boundary.
The classes keep their names and behaviour; import them from the new
module (no aliases are kept).

- `scmle.evaluation.calibration.groups.Horizon` (J7) -> `scmle.evaluation.calibration.survival.Horizon`
- `scmle.explainability.faithfulness.Value` (A3/H17) -> `scmle.explainability.shadows.Value`
- `scmle.evaluation.privacy.membership.Membership` -> `scmle.evaluation.privacy.separation.Membership`

## Typing repairs (B6)

- `scmle.contracts.errors.ScmleError.reason(error)` -> `ScmleError.disclose(error)`, so the `reason` attribute of `TokenError`, `DeniedError`, `RefusedError` and `TornError` no longer shadows it
- `scmle.deploy.release_state.STATE_FILE`, `STATE_FORMAT` (and `status.STATE_FILE`, `status.STATE_FORMAT`) -> `scmle.contracts.releases.FILE`, `releases.FORMAT`, so `scmle.trail` reads the release-state format without importing `scmle.deploy`
