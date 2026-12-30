"""The planning steps of a trail: question, framing and stakeholder."""

from collections.abc import Mapping
import hmac
import logging
from typing import Any

from scmle.assurance.charter import contracts
from scmle.assurance.framing import costs
import scmle.assurance.framing.draft
from scmle.contracts import signing
import scmle.contracts.records
from scmle.trail import inputs
from scmle.trail import records
from scmle.trail.trace import finding
from scmle.trail.trace import reader

logger = logging.getLogger(__name__)


class Planning(reader.Reader):
    """Derives the chartered question, its framing and the stakeholder step."""

    def question(self) -> None:
        """Derives the chartered question; the charter must be signed.

        The charter hash is recomputed over the stored charter text, and the
        charter is read through `Charter.parse`, so a charter of another
        schema version or one that is not a valid charter is a finding.
        """
        name = "question"
        wrapper = self.json("run/analysis_charter.json", name)
        facts: dict[str, Any] = {}
        if isinstance(wrapper, dict) and "charter" in wrapper:
            stored = wrapper["charter"]
            self.charter = signing.Signer.digest(stored)
            if self.charter != wrapper.get("charter_hash"):
                self.problem(
                    finding.TAMPERED,
                    name,
                    "the charter hash does not match its text",
                )
            charter = self.decode(
                "run/analysis_charter.json",
                name,
                contracts.Charter.parse,
                stored,
            )
            if charter is not None:
                facts = {
                    "charter_hash": self.charter,
                    "question": charter.question,
                    "target": charter.estimand.target,
                    "unit": charter.unit,
                    "moment": charter.estimand.moment,
                    "population": charter.estimand.population,
                    "summary": charter.estimand.summary,
                    "alpha": str(charter.budget.confirmation.alpha),
                }
            self.verify(wrapper, stored, name)
        self.add(name, ["run/analysis_charter.json"], facts, [])

    def verify(
        self, wrapper: Mapping[str, Any], charter: Any, step: str
    ) -> None:
        """Records a finding unless the charter's HMAC verifies.

        A finding of kind `unsigned_step` is recorded if the wrapper has no
        signature, no analyst key was supplied, or the signature does not
        match the analyst key.

        Args:
            wrapper: The stored charter with its signature and hash.
            charter: The charter text that was signed.
            step: The step kind findings are recorded against.
        """
        signature = wrapper.get("signature")
        key = self.keys.get("analyst")
        if not signature:
            self.problem(
                finding.UNSIGNED, step, "the charter carries no signature"
            )
        elif key is None:
            self.problem(
                finding.UNSIGNED,
                step,
                "no analyst key supplied to check the charter",
            )
        else:
            expected = signing.Signer(key=key).mac(charter)
            if not hmac.compare_digest(str(signature), expected):
                self.problem(
                    finding.UNSIGNED,
                    step,
                    "the charter signature does not verify",
                )

    def framing(self) -> None:
        """Derives the framing draft, its questions and the cost model.

        The draft is read at its one stored version and the cost model
        through `costs.Tariff.decode`; a record of another version, or a
        cost model that is not a valid one, is a finding.
        """
        name = "framing"
        files = [f"framing/{n}" for n in records.FRAMING_FILES]
        draft = self.decode(files[0], name, self.drafted)
        questions = self.json(files[1], name)
        cost = self.decode(files[2], name, costs.Tariff.decode)
        facts: dict[str, Any] = {}
        if draft is not None:
            written, read = draft
            if written != self.charter:
                self.problem(
                    finding.IDENTITY,
                    name,
                    "the framing draft was written for another charter",
                )
            facts.update(read)
        if isinstance(questions, dict):
            facts["questions"] = len(questions.get("questions", []))
        if cost is not None:
            wrapper = self.json("run/analysis_charter.json", name) or {}
            chartered = wrapper.get("charter", {}).get("costs")
            if chartered != cost.encode():
                self.problem(
                    finding.IDENTITY,
                    name,
                    "the cost model on file is not the one in the charter",
                )
            facts["costs"] = {
                "c_00": cost.c_00,
                "c_01": cost.c_01,
                "c_10": cost.c_10,
                "c_11": cost.c_11,
            }
            facts["origins"] = [s.value for s in cost.sources]
            facts["threshold"] = cost.threshold
        self.add(name, files, facts, ["question"])

    @staticmethod
    def drafted(raw: Any) -> tuple[Any, Mapping[str, Any]]:
        """Reads a stored framing draft at its one version.

        Args:
            raw: The stored `framing_draft.json`.

        Returns:
            The charter hash the draft was written for, and its facts: the
            status, the sources of the drafted fields, the fields an LLM
            filled, the open items and whether every data check passed.

        Raises:
            InputError: If the draft is of another schema version.
            KeyError: If a field is missing.
        """
        draft = scmle.contracts.records.Version(
            scmle.assurance.framing.draft.Draft.current, "Draft"
        ).load(raw)
        fields = draft["fields"]
        return draft["charter_hash"], {
            "status": draft["status"],
            "sources": sorted(set(fields.values())),
            "llm": sorted(k for k, v in fields.items() if v == "llm"),
            "pending": list(draft["pending"]),
            "checked": all(c["ok"] for c in draft["checks"]),
        }

    def stakeholder(self) -> None:
        """Derives the KPIs, acceptance criteria and approved expectation."""
        name = "stakeholder"
        statements = inputs.Inputs(record=self.inputs)
        found = statements.lint()
        for detail in found:
            self.problem(finding.MISSING_LINK, name, f"inputs.json: {detail}")
        problem = statements.diagnose(
            "stakeholder", self.keys.get("stakeholder")
        )
        if problem:
            self.problem(finding.UNSIGNED, name, problem)
        if self.inputs.get("charter_hash") != self.charter:
            self.problem(
                finding.IDENTITY, name, "inputs.json names another charter hash"
            )
        section = self.inputs.get("stakeholder", {})
        results = self.evaluate(section.get("acceptance", []), name)
        for item in results:
            if not item["passed"]:
                self.problem(
                    finding.NOT_MET,
                    name,
                    f"acceptance {item['id']}: {item['path']} "
                    f"{item['op']} {item['value']} is not met "
                    f"(observed {item['observed']})",
                )
        self.add(
            name,
            [records.INPUTS],
            {
                "stakeholder": section.get("name"),
                "kpis": section.get("kpis", []),
                "acceptance": results,
                "expectation": section.get("expectation", {}),
                "signed": problem is None,
            },
            ["question", "framing"],
        )
