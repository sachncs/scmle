"""The registered C19 studies, their decision and the written report.

docs/preregistration/c19.md fixes ten studies, each a probe and a family
at a stated effect, run on a planted arm and its clean twin over the same
seeds (`planted.arms.Study`). Eight are statistical rows, decided by the
`detect` floor and the `alarm` ceiling; two are deterministic (H1, H9),
decided by the exact rule (every planted seed detected, no clean seed
flagged). C19 holds when every row passes, an intersection-union test at
the unadjusted `alpha`; Holm-adjusted exact binomial p-values over the
sixteen statistical rows are reported and decide nothing.
"""

import dataclasses
import hashlib
import logging
import pathlib

import numpy
from scipy import stats

from benchmarks import acceptance
from benchmarks.evidence.explanations import defects
from benchmarks.evidence.planted import arms
from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import streams
from scmle.evaluation.holistic import multiplicity
from scmle.evaluation.holistic import probe
from scmle.explainability import disagreement
from scmle.explainability import faithfulness
from scmle.explainability import sanity
from scmle.explainability import stability

logger = logging.getLogger(__name__)

HERE = pathlib.Path(__file__).resolve().parent
# The stored raw results, next to the other evidence summaries.
OUTPUT = HERE.parent / "explanations.json"
# The module name of both seed streams: explanations.development and the
# registered run's validation stream.
MODULE = "explanations"
# Seeds per arm of a smoke run. Derivation: two seeds per arm show every
# study builds, runs and decides, inside a minute for all ten studies; a
# smoke run decides nothing (c19.md, Split).
SMOKE = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Design:
    """One registered study: a probe and a family at its stated effect.

    Attributes:
        name: The study's name in c19.md.
        probe: The honest probe class.
        family: The family record, planted.
        exact: Whether the row is deterministic (the exact rule).
    """

    name: str
    probe: type[probe.Probe]
    family: families.Family
    exact: bool = False

    @classmethod
    def registered(
        cls, variables: dict[str, acceptance.Variable]
    ) -> tuple["Design", ...]:
        """The ten studies of c19.md, in its table's order.

        Args:
            variables: As returned by `acceptance.load`.

        Returns:
            Every design, its effect read from the `C19_` variables.
        """
        unfaithful = families.Unfaithful(effect=variables["C19_weight"].value)
        broken = defects.Broken(
            effect=1.0, budget=int(variables["C19_budget"].value)
        )
        interacting = defects.Interacting(
            effect=variables["C19_interaction"].value
        )
        shortcut = families.Shortcut(effect=variables["C19_shortcut"].value)
        return (
            cls(
                name="additivity",
                probe=sanity.Additivity,
                family=unfaithful,
                exact=True,
            ),
            cls(
                name="randomization",
                probe=sanity.Randomization,
                family=unfaithful,
            ),
            cls(name="agreement", probe=sanity.Agreement, family=unfaithful),
            cls(
                name="deletion", probe=faithfulness.Deletion, family=unfaithful
            ),
            cls(name="removal", probe=faithfulness.Removal, family=unfaithful),
            cls(name="labels", probe=stability.Randomized, family=broken),
            cls(
                name="invariance",
                probe=stability.Invariance,
                family=broken,
                exact=True,
            ),
            cls(name="neighbours", probe=stability.Neighbours, family=broken),
            cls(
                name="interaction",
                probe=disagreement.Heterogeneity,
                family=interacting,
            ),
            cls(name="shortcut", probe=disagreement.Shortcut, family=shortcut),
        )

    def run(
        self,
        stream: streams.Stream,
        seeds: int,
        variables: dict[str, acceptance.Variable],
    ) -> "Outcome":
        """Runs both arms of the study.

        Args:
            stream: The seed stream.
            seeds: Seeds per arm.
            variables: As returned by `acceptance.load`.

        Returns:
            The outcome.
        """
        study = arms.Study(
            family=self.family, probe=self.probe, stream=stream, seeds=seeds
        )
        found = study.run(variables)
        logger.info(
            "study %s: %d of %d detected, %d of %d alarms",
            self.name,
            found.planted.hits,
            seeds,
            found.clean.hits,
            seeds,
        )
        return Outcome(design=self, result=found)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """Both arms of one study and its decision.

    Attributes:
        design: The study.
        result: The planted and clean tallies.
    """

    design: Design
    result: arms.Result

    @property
    def passed(self) -> bool:
        """Whether the row passes its registered rule.

        Returns:
            For a deterministic row, every planted seed detected and no
            clean seed flagged; otherwise both Clopper-Pearson rows.
        """
        planted, clean = self.result.planted, self.result.clean
        if self.design.exact:
            return planted.hits == planted.seeds and clean.hits == 0
        return self.result.passed

    def pvalues(self) -> tuple[float, float]:
        """Exact one-sided binomial p-values of both arms.

        Returns:
            `P(X >= hits)` under `Binomial(seeds, detect)` for the planted
            arm and `P(X <= alarms)` under `Binomial(seeds, alarm)` for the
            clean arm.
        """
        planted, clean = self.result.planted, self.result.clean
        detected = stats.binom.sf(
            planted.hits - 1, planted.seeds, planted.threshold
        )
        alarmed = stats.binom.cdf(clean.hits, clean.seeds, clean.threshold)
        return float(detected), float(alarmed)

    def encode(self) -> dict[str, object]:
        """The outcome as a JSON-ready mapping.

        Returns:
            The study's name, ids, probe, family, rule, both tallies and
            `passed`.
        """
        return {
            "study": self.design.name,
            "ids": list(self.design.probe.ids),
            "probe": self.result.planted.probe,
            "family": self.design.family.name,
            "effect": self.design.family.level,
            "rule": "exact" if self.design.exact else "clopper-pearson",
            "planted": self.result.planted.encode(),
            "clean": self.result.clean.encode(),
            "passed": self.passed,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Report:
    """Every study of one run, decided.

    Attributes:
        stream: The stream label the seeds came from.
        seeds: Seeds per arm.
        smoke: Whether the run is a smoke run (decides nothing).
        digest: SHA-256 of the evidence modules (`Evidence.digest`).
        outcomes: One per study run, in registration order.
    """

    stream: str
    seeds: int
    smoke: bool
    digest: str
    outcomes: tuple[Outcome, ...]

    @property
    def passed(self) -> bool:
        """Whether C19 holds: every row of every registered study passes.

        Returns:
            True only when all ten studies ran and passed.
        """
        complete = len(self.outcomes) == len(
            Design.registered(acceptance.load())
        )
        return complete and all(found.passed for found in self.outcomes)

    def holm(self) -> list[dict[str, object]]:
        """Holm-adjusted p-values of the statistical rows (decide nothing).

        Returns:
            One entry per statistical arm: study, arm, raw and adjusted
            p-value.
        """
        entries = [
            (found.design.name, arm, value)
            for found in self.outcomes
            if not found.design.exact
            for arm, value in zip(
                ("planted", "clean"), found.pvalues(), strict=True
            )
        ]
        if not entries:
            return []
        adjusted = multiplicity.Holm().adjust(
            numpy.array([value for name, arm, value in entries])
        )
        return [
            {"study": name, "arm": arm, "pvalue": value, "holm": float(level)}
            for (name, arm, value), level in zip(entries, adjusted, strict=True)
        ]

    def encode(self) -> dict[str, object]:
        """The report as a JSON-ready mapping, failures first.

        Returns:
            The claim, stream, seeds, smoke flag, digest, the failed
            studies' names, every outcome (failed ones first), the Holm
            reading and `passed`.
        """
        ordered = sorted(self.outcomes, key=lambda found: found.passed)
        return {
            "claim": "C19",
            "registration": "docs/preregistration/c19.md",
            "stream": self.stream,
            "seeds": self.seeds,
            "smoke": self.smoke,
            "digest": self.digest,
            "failed": [
                found.design.name for found in ordered if not found.passed
            ],
            "outcomes": [found.encode() for found in ordered],
            "holm": self.holm(),
            "passed": self.passed,
        }


class Evidence:
    """Runs the registered C19 studies on one stream."""

    def run(
        self,
        split: streams.Split,
        seeds: int,
        names: tuple[str, ...] = (),
        smoke: bool = False,
    ) -> Report:
        """Runs the chosen studies.

        Args:
            split: The stream's split; validation only for the registered
                run.
            seeds: Seeds per arm.
            names: Studies to run, every registered one when empty.
            smoke: Whether the run is a smoke run.

        Returns:
            The report.

        Raises:
            ValueError: If a name is not a registered study.
        """
        variables = acceptance.load()
        designs = Design.registered(variables)
        known = {design.name for design in designs}
        unknown = sorted(set(names) - known)
        if unknown:
            raise ValueError(f"not registered C19 studies: {unknown}")
        stream = streams.Stream(module=MODULE, split=split)
        chosen = [d for d in designs if not names or d.name in names]
        logger.info(
            "C19 on %s: %d studies, %d seeds per arm",
            stream.label,
            len(chosen),
            seeds,
        )
        return Report(
            stream=stream.label,
            seeds=seeds,
            smoke=smoke,
            digest=self.digest(),
            outcomes=tuple(d.run(stream, seeds, variables) for d in chosen),
        )

    def digest(self) -> str:
        """SHA-256 of this package and the shared generator.

        c19.md, Grader: every module of `benchmarks/evidence/explanations`
        and `benchmarks/evidence/planted`, each by name and content.

        Returns:
            The hex digest.
        """
        found = hashlib.sha256()
        files = [*HERE.glob("*.py"), *(HERE.parent / "planted").glob("*.py")]
        for path in sorted(
            files, key=lambda item: (item.parent.name, item.name)
        ):
            found.update(f"{path.parent.name}/{path.name}".encode())
            found.update(path.read_bytes())
        return found.hexdigest()
