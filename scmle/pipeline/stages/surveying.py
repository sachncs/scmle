"""Profiling and curation of the development rows."""

import dataclasses
import logging
from typing import Any

import pandas

from scmle.contracts import tasks
import scmle.contracts.data
from scmle.data import feature_graph
from scmle.data.profiling import label_noise
from scmle.data.profiling import representativeness
from scmle.data.readers import tabular
from scmle.evaluation import uplift
from scmle.pipeline import engine
from scmle.pipeline import products
from scmle.pipeline import profiler
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import labelling

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Portrait(products.Derived):
    """The development rows' profile and the curation report built on it.

    Attributes:
        profile: The development-set profile (`contracts.data.Portrait`).
        curation: The curation report, or None when none was written.
    """

    profile: scmle.contracts.data.Portrait
    curation: scmle.contracts.data.Curation | None

    def summary(self) -> object:
        """The profile and the curation report.

        Returns:
            The identity of the portrait.
        """
        return {
            "profile": self.profile.encode(),
            "curation": None
            if self.curation is None
            else self.curation.encode(),
        }


class Surveying(labelling.Labelling):
    """The development rows profiled, curated and annotated.

    Part of `Profiling`, which inherits these methods unchanged;
    abstract, never run on its own.
    """

    def survey(
        self,
        board: engine.Board,
        spec: tasks.Config,
        task: tasks.Task,
        frame: pandas.DataFrame,
        split: Any,
    ) -> tuple[
        scmle.contracts.data.Portrait,
        pandas.DataFrame,
        dict[str, float | bool | str | None] | None,
    ]:
        """Profiles the development rows of a split through their kind.

        The kind decides how its rows are profiled (`kinds.Kind.survey`):
        a document's text stays text however short the corpus is.

        Args:
            board: The run's board, holding the intake and the resolution.
            spec: The project specification.
            task: The resolved task.
            frame: The whole loaded data.
            split: The split whose development rows are profiled.

        Returns:
            The profile, with the feature graph, cleaning notes, quality notes
            and (for an uplift task) the propensity finding attached, the
            development frame, and for an uplift task how well the covariates
            predict treatment (else None).
        """
        development = split.features.assign(**{spec.data.target: split.target})
        intake = board.get(ingestion.Intake)
        notes = board.get(labelling.Resolution).notes
        profile = intake.kind.survey(
            spec,
            development,
            intake.manifest,
            task,
            intake.read,
            len(frame),
            # The duplication test counts every row the split saw, so a
            # copy and its source on opposite sides of the split are seen
            # as a pair; the test rows enter as multiplicity counts only.
            counted=frame,
        )
        profile = self.graft(spec, profile)
        if notes:
            profile = dataclasses.replace(
                profile,
                quality=profile.quality + tuple(notes),
            )
        profile = self.annotate(spec, task, development, profile)
        if task is not tasks.Task.UPLIFT:
            return profile, development, None
        propensity = uplift.Propensity.randomised(
            split.features.drop(columns=[spec.data.treatment], errors="ignore"),
            split.features[spec.data.treatment].to_numpy(),
            spec.validation.seed,
        )
        finding = f"treatment assignment: {propensity.note}"
        profile = dataclasses.replace(
            profile,
            quality=(*profile.quality, finding),
        )
        return profile, development, propensity.encode()

    def curate(
        self,
        board: engine.Board,
        frame: pandas.DataFrame,
        development: pandas.DataFrame,
        profile: scmle.contracts.data.Portrait,
    ) -> Portrait:
        """Writes the curation report and dataset card.

        Curation findings are advisory observations for a person to review;
        the conditions that stop a run are the registered validation and
        split gates (`gates.toml`). A blocking check here could never fire,
        because every observation is recorded as non-blocking (GATE-1).

        Args:
            board: The run's board, holding the intake; receives the
                artifacts written.
            frame: The whole loaded data.
            development: The development rows that were profiled.
            profile: The dataset profile.

        Returns:
            The portrait: the profile and its curation report.
        """
        intake = board.get(ingestion.Intake)
        source = (
            intake.stream[1].rows if intake.stream is not None else len(frame)
        )
        curation = scmle.contracts.data.Curation(
            manifest=intake.manifest,
            source=source,
            rows=len(development),
            read=intake.read,
            streamed=intake.stream is not None,
            notes=tuple(board.get(labelling.Resolution).notes),
            quality=tuple(
                scmle.contracts.data.Finding.glean(finding, "quality")
                for finding in profile.quality
            ),
            risks=tuple(
                scmle.contracts.data.Finding.glean(finding, "risk")
                for finding in profile.risks
            ),
            features={
                "numeric": profile.plan.numeric,
                "categorical": profile.plan.categorical,
                "text": profile.plan.text,
            },
            dropped=profile.plan.dropped,
        )
        card = scmle.contracts.data.Datasheet.distill(curation)
        board.journal.write("dataset_profile.json", profile.encode())
        board.journal.write("curation_report.json", curation.encode())
        board.journal.write("dataset_card.json", card.encode())
        board.journal.emit(
            "curation.completed",
            "dataset curation findings and feature decisions recorded",
            (
                "curation_report.json",
                "dataset_profile.json",
                "dataset_card.json",
            ),
            {
                "source_rows": source,
                "profiled_rows": len(development),
                "quality_findings": len(profile.quality),
                "risk_findings": len(profile.risks),
            },
        )
        return Portrait(profile=profile, curation=curation)

    @staticmethod
    def annotate(
        spec: tasks.Config,
        task: tasks.Task,
        development: pandas.DataFrame,
        profile: scmle.contracts.data.Portrait,
    ) -> scmle.contracts.data.Portrait:
        """Appends label-noise and representativeness findings.

        Representativeness is assessed only when the data specification names a
        reference sample.

        Args:
            spec: The project specification.
            task: The resolved task; label noise is assessed for binary and
                multiclass tasks only, and only if numeric features exist.
            development: The development rows.
            profile: The dataset profile to extend.

        Returns:
            The profile with the new findings and their evidence appended, or
            `profile` itself if there are none.
        """
        present = set(development.columns)
        columns = [c for c in profile.plan.numeric if c in present]
        categorical = [c for c in profile.plan.categorical if c in present]
        notes: list[str] = []
        evidence: list[dict[str, object]] = []
        if columns and task in (
            tasks.Task.BINARY,
            tasks.Task.MULTICLASS,
        ):
            observation = label_noise.Check(
                development[columns],
                development[spec.data.target],
                spec.validation.seed,
            ).inspect(
                allowance=spec.resources.budget * label_noise.SHARE,
                threads=profiler.Profiler.cap(spec.resources.cpu),
            )
            if observation.note:
                notes.append(observation.note)
            evidence.append(observation.evidence)
        if spec.data.reference:
            reference = tabular.Loader().load(spec.data.reference)
            observation = representativeness.Comparison(
                development[columns + categorical],
                reference,
                spec.validation.seed,
            ).assess()
            if observation.note:
                notes.append(observation.note)
            evidence.append(observation.evidence)
        if not notes and not evidence:
            return profile
        return dataclasses.replace(
            profile,
            quality=(*profile.quality, *notes),
            evidence=(*profile.evidence, *evidence),
        )

    @staticmethod
    def graft(
        spec: tasks.Config, profile: scmle.contracts.data.Portrait
    ) -> scmle.contracts.data.Portrait:
        """Adds the feature graph to the profile's feature plan.

        Row-wise nodes become numeric model features computed inside the
        pipeline; ordered nodes are already columns of the profiled frame. Raw
        columns the graph reads but the model does not use are recorded as
        `extra_inputs`, so inference knows what the caller must supply.

        Args:
            spec: Project specification.
            profile: Profile whose plan lacks the graph.

        Returns:
            A profile whose feature plan carries the graph, or `profile`
            itself if the specification has no feature graph nodes.
        """
        graph = spec.derivation
        if not graph.nodes:
            return profile
        derivation = feature_graph.Graph(nodes=tuple(graph.nodes))
        ordered, rowwise = derivation.segregate()
        plan = profile.plan
        computed = {n.name for n in graph.nodes} | plan.engineered
        needed = derivation.roots(computed)
        if ordered:
            needed += [
                c
                for c in (spec.data.group, spec.data.time)
                if c and c not in needed
            ]
        used = set(plan.features) | {n.name for n in rowwise}
        extra = tuple(
            dict.fromkeys([*plan.extras, *(c for c in needed if c not in used)])
        )
        widened = dataclasses.replace(
            plan,
            numeric=plan.numeric + tuple(n.name for n in rowwise),
            derived=plan.derived + tuple(rowwise),
            series=tuple(ordered),
            extras=extra,
        )
        return dataclasses.replace(profile, plan=widened)
