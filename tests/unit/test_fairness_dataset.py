"""Tests for the AIF360 bridge and the C19 power rule of the fairness package."""

import numpy
import pandas
import pytest

from scmle.contracts import errors
from scmle.evaluation.fairness import dataset
from tests import planted


class TestCoding:
    def test_majority_level_is_privileged_by_default(self):
        features = pandas.DataFrame({"group": ["b", "a", "b", "b"]})
        coding = dataset.Coding.read(features, ("group",))
        item = coding.attributes[0]
        assert item.rule == "majority"
        assert item.privileged == 1.0 and item.codes == (0.0, 1.0)

    def test_declared_level_is_privileged(self):
        features = pandas.DataFrame({"group": ["b", "a", "b", "b"]})
        coding = dataset.Coding.read(features, ("group",), {"group": ("a",)})
        assert coding.attributes[0].privileged == 0.0
        assert coding.attributes[0].rule == "declared"

    def test_missing_values_form_their_own_group(self):
        features = pandas.DataFrame({"group": ["a", None, "b", "a"]})
        coding = dataset.Coding.read(features, ("group",))
        assert dataset.MISSING in coding.attributes[0].codes

    @pytest.mark.parametrize(
        ("sensitive", "privileged", "message"),
        [
            ((), None, "not declared"),
            (("absent",), None, "not features"),
            (("constant",), None, "one group"),
            (("group",), {"group": ("zz",)}, "does not occur"),
        ],
    )
    def test_refusals(self, sensitive, privileged, message):
        features = pandas.DataFrame({"group": ["a", "b"], "constant": [1, 1]})
        with pytest.raises(errors.InputError, match=message):
            dataset.Coding.read(features, sensitive, privileged)

    def test_label_name_avoids_sensitive_columns(self):
        features = pandas.DataFrame({"outcome": [0, 1]})
        assert dataset.Coding.read(features, ("outcome",)).label() == "outcomex"


class TestPanel:
    def test_binary_input_gives_one_bridge(self):
        panel = dataset.Panel.build(planted.Planted.binary().inputs())
        assert len(panel.bridges) == 1 and panel.bridges[0].scored
        bridge, item = panel.pairs()[0]
        metric = bridge.metric(item)
        assert -1.0 <= metric.statistical_parity_difference() <= 1.0

    def test_multiclass_input_gives_one_bridge_per_class(self):
        panel = dataset.Panel.build(planted.Planted.multiclass().inputs())
        assert len(panel.bridges) == 3

    def test_subset_keeps_repeats(self):
        panel = dataset.Panel.build(planted.Planted.binary().inputs())
        part = panel.subset(numpy.array([0, 0, 1]))
        assert part.bridges[0].truth.labels.shape == (3, 1)

    def test_shifted_weights_move_the_base_rate(self):
        bridge = dataset.Panel.build(planted.Planted.binary().inputs()).bridges[
            0
        ]
        item = bridge.attributes[0]
        before = bridge.metric(item).base_rate()
        after = bridge.shifted(0.1).metric(item).base_rate()
        assert after == pytest.approx(before + 0.1, abs=0.01)

    def test_cells_cross_every_sensitive_column(self):
        features = pandas.DataFrame(
            {"group": [0, 0, 1, 1, 0], "band": [0, 1, 0, 1, 1]}
        )
        coding = dataset.Coding.read(features, ("group", "band"))
        labels = numpy.array([0, 1, 1, 0, 1])
        bridge = dataset.Bridge.build(coding, labels, labels)
        assert len(bridge.cells()) == 4 and not bridge.scored
        assert bridge.indexed().index.names == ["group", "band"]


class TestScored:
    @staticmethod
    def average(truth, predicted):
        del truth
        return float(numpy.mean(predicted))

    def test_difference_reads_unprivileged_minus_privileged(self):
        inputs = planted.Planted.regression().inputs()
        scored = dataset.Scored.build(inputs)
        item = scored.coding.attributes[0]
        everything = numpy.arange(len(scored.truth))
        gap = scored.difference(self.average, item, everything)
        inside = scored.coding.frame[item.name].to_numpy() == item.privileged
        expected = (
            scored.predicted[~inside].mean() - scored.predicted[inside].mean()
        )
        assert gap == pytest.approx(expected)


class TestPower:
    def test_required_size_matches_the_closed_form(self):
        rule = dataset.Power(alpha=0.05, power=0.80, effect=0.10)
        # (1.95996 + 0.84162)^2 * (0.25 + 0.25) / 0.01 = 392.4
        assert rule.size(0.5) == 393

    def test_more_comparisons_need_more_rows(self):
        rule = dataset.Power(alpha=0.05, power=0.80, effect=0.10)
        assert rule.size(0.5, comparisons=4) > rule.size(0.5)

    def test_small_groups_are_not_powered(self):
        rule = dataset.Power(alpha=0.05, power=0.80, effect=0.10)
        sizes = rule.check([(20.0, 40.0, 20.0, 40.0)])
        assert not sizes.powered and sizes.rows == 40
        assert "under-powered" in sizes.describe(0.8, 0.1)

    def test_large_groups_are_powered(self):
        rule = dataset.Power(alpha=0.05, power=0.80, effect=0.10)
        assert rule.check([(1000.0, 2000.0, 1000.0, 2000.0)]).powered

    def test_rates_of_zero_still_need_rows(self):
        rule = dataset.Power(alpha=0.05, power=0.80, effect=0.10)
        assert not rule.check([(0.0, 5.0, 0.0, 5.0)]).powered

    def test_no_comparison_is_never_powered(self):
        rule = dataset.Power(alpha=0.05, power=0.80, effect=0.10)
        assert not rule.judge([]).powered
