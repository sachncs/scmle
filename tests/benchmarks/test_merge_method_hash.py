"""The certifiers store the `method_hash` the gate readers compare."""

from benchmarks.qualification import f11_certify
from benchmarks.qualification import loop_certify
from scmle.decision import threshold
import scmle.governance.loop.warrant


class TestMergeMethodHash:
    """The merge method hash tests."""

    @staticmethod
    def runner(runs, base):
        """A gate measurement that runs nothing."""
        return {"passed": True}

    def test_f11_writes_each_threshold_gate_its_method_hash(self, monkeypatch):
        names = dict.fromkeys(f11_certify.RUNNERS, (self.runner, 2))
        monkeypatch.setattr(f11_certify, "RUNNERS", names)
        document = f11_certify.certify_all()
        methods = threshold.Thresholding.fingerprint()
        for key in threshold.GATES:
            assert document["gates"][key]["method_hash"] == methods[key]

    def test_the_loop_writes_h1_and_h2_the_alarm_method_hash(self, monkeypatch):
        names = dict.fromkeys(loop_certify.RUNNERS, (self.runner, 2))
        monkeypatch.setattr(loop_certify, "RUNNERS", names)
        document = loop_certify.certify_all()
        current = scmle.governance.loop.warrant.Retraining.fingerprint()
        for key in scmle.governance.loop.warrant.GATES:
            assert document["gates"][key]["method_hash"] == current
