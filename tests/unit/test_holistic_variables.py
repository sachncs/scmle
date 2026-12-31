"""Tests that each release gate variable reaches the probe the gate judges.

A gate re-judges a probe's interval against its own variable
(`assurance.gates`); the probe, configured from the same `gates` section
(`diagnostics.Diagnostic.configure`), must hold the same value, so the card
states the bar the release applied.
"""

import dataclasses

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import assessment
from scmle.evaluation.holistic import gates
from scmle.evaluation.holistic import probe

# Gate variables no probe holds, with the reason. `alpha` of the interval
# gate is the nominal miscoverage: the coverage probes request fixed
# 0.95 regions (`groups.Coverage.nominal`), so `alpha` reaches the J1
# probes and the multiplicity review only.
UNREAD = {("intervals", "alpha")}


class TestVariables:
    @staticmethod
    def registry() -> dict[str, list[type[probe.Probe]]]:
        """The loaded probe registry.

        Returns:
            Probes by catalogue id.
        """
        assessment.Lineup.load()
        return probe.Probe.registry

    def judged(self) -> list[tuple[str, str, list[type[probe.Probe]]]]:
        """Every gate variable of `assurance.gates` with the probes it judges.

        Returns:
            (gate name, variable, probes of the gate's ids) triples.
        """
        declared = set(tasks.Gates.model_fields)
        found = self.registry()
        return [
            (gate.name, field.name, [k for c in gate.ids for k in found[c]])
            for gate in gates.Gates.default().gates
            for field in dataclasses.fields(gate)
            if field.name in declared
        ]

    def test_every_gate_variable_is_read_by_a_probe_it_judges(self) -> None:
        triples = self.judged()
        assert triples
        for gate, name, kinds in triples:
            read = any(name in kind.variables for kind in kinds)
            assert read is ((gate, name) not in UNREAD), (gate, name)

    def test_a_declared_gate_variable_sets_the_probe_bar(self) -> None:
        found = self.registry()
        sections = {diagnostics.GATES: {"pii": 0.02, "leak": 0.7, "floor": 0.8}}
        (scan,) = found["G20"]
        (loss,) = found["G1"]
        (heldout,) = found["A1"]
        assert scan.configure(sections).pii == 0.02
        assert loss.configure(sections).leak == 0.7
        assert heldout.configure(sections).floor == 0.8

    def test_an_undeclared_gate_variable_keeps_the_probe_default(self) -> None:
        (scan,) = self.registry()["G20"]
        assert (
            scan.configure({diagnostics.GATES: {"pii": None}}).pii == scan.pii
        )
        assert scan.configure({}).pii == scan.pii
