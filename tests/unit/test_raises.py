"""Owned modules raise scmle errors, never bare built-in errors (ERR-20).

A bare `ValueError`, `TypeError` or `RuntimeError` mixes bad input with a
defect, so a gate cannot tell them apart. Each raise below must be an
`errors.ScmleError`; where it replaced a built-in it still subclasses that
built-in, except where the error names a fault drill or an internal defect.
"""

import ast
import pathlib

import numpy
import pytest

from scmle.contracts import errors
from scmle.contracts import lineage
from scmle.contracts import reliability
from scmle.contracts import serving
from scmle.data.readers import incremental
import scmle.data.readers.registry
from scmle.evaluation import envelope
from scmle.evaluation.parameter_estimation import references
from scmle.evaluation.parameter_estimation import reml
from scmle.explainability import interaction
import scmle.governance.registry
from scmle.rehearsal.local_faults import executor

ROOT = pathlib.Path(__file__).resolve().parents[2]
BUILTINS = frozenset({"ValueError", "TypeError", "RuntimeError"})
OWNED = (
    "scmle/contracts/serving.py",
    "scmle/contracts/budgets.py",
    "scmle/contracts/performance.py",
    "scmle/evaluation/envelope.py",
    "scmle/evaluation/parameter_estimation",
    "scmle/evaluation/sequential",
    "scmle/explainability",
    "scmle/rehearsal",
)


class Result:
    """A stand-in optimizer result with every check passing by default."""

    success = True
    status = 0
    nit = 3
    nfev = 4
    x = numpy.zeros(2)
    fun = 1.0
    jac = numpy.zeros(2)


class TestRaises:
    """The raises tests."""

    @staticmethod
    def sources():
        """Every Python file of the owned paths."""
        for entry in OWNED:
            path = ROOT / entry
            yield from sorted(path.rglob("*.py")) if path.is_dir() else [path]

    @staticmethod
    def bare(tree):
        """Lines of each raise of a bare built-in error in a tree."""
        found = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                target = node.exc.func
                name = getattr(target, "attr", None) or getattr(
                    target, "id", ""
                )
                if name in BUILTINS:
                    found.append(node.lineno)
        return found

    @pytest.mark.parametrize(
        "path", list(sources()), ids=lambda path: str(path.relative_to(ROOT))
    )
    def test_no_owned_module_raises_a_bare_builtin(self, path):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert self.bare(tree) == []

    @pytest.mark.parametrize(
        ("payload", "kind", "message"),
        [
            ([], errors.KindError, "must be a JSON object"),
            ({"records": [{}], "x": 1}, errors.InputError, "unknown request"),
            ({"records": {}}, errors.KindError, "'records' must be a list"),
            ({"records": []}, errors.InputError, "must not be empty"),
            ({"records": [1]}, errors.KindError, "every record"),
            (
                {"records": [{}], "expected_schema_digest": 3},
                errors.KindError,
                "must be text",
            ),
        ],
    )
    def test_a_bad_request_raises_an_input_error(self, payload, kind, message):
        with pytest.raises(kind, match=message) as caught:
            serving.Inquiry.parse(payload, 10)
        assert type(caught.value) is kind

    def test_a_missing_temporary_report_is_an_internal_error(self):
        with pytest.raises(
            errors.ScmleError, match="temporary report"
        ) as caught:
            envelope.Envelope.require(None)
        assert caught.value.category == "internal"
        assert not isinstance(caught.value, RuntimeError)

    def test_a_malformed_interaction_term_is_a_kind_error(self):
        with pytest.raises(errors.KindError, match="invalid shape"):
            interaction.Pairwise.rank(
                {"mean_absolute_interaction": "x", "features": []}
            )

    def test_misaligned_reference_folds_are_an_input_error(self):
        inputs = {"fold_assignments": numpy.zeros(2)}
        with pytest.raises(errors.InputError, match="fold assignments"):
            references.Reference(
                values=numpy.zeros(3), coefficients=None, policy=None
            ).crossfit(inputs)

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [
            ("status", "0", "invalid status"),
            ("nit", -1, "iteration diagnostics"),
            ("x", numpy.array([5.0, 0.0]), "out-of-bounds"),
        ],
    )
    def test_an_invalid_optimizer_result_is_an_input_error(
        self, field, value, message
    ):
        result = Result()
        setattr(result, field, value)
        with pytest.raises(errors.InputError, match=message):
            reml.Search.vet(result, ((-1.0, 1.0), (-1.0, 1.0)))

    def test_a_failing_fault_handler_is_a_reliability_error(self, tmp_path):
        class Broken(executor.Executor):
            __slots__ = ()

            def expire(self):
                raise OSError("boom")

        with pytest.raises(errors.ReliabilityError, match="scenario failed"):
            Broken(root=tmp_path).execute(reliability.Contingency.TIMEOUT)

    def test_evidence_other_than_the_plan_is_a_reliability_error(
        self, tmp_path
    ):
        class Short(executor.Executor):
            __slots__ = ()

            def expire(self):
                return super().expire()[:2]

        with pytest.raises(errors.ReliabilityError, match="returned evidence"):
            Short(root=tmp_path).execute(reliability.Contingency.TIMEOUT)

    @staticmethod
    def defect(original):
        """Wraps a method so its second call raises a defect, not a rejection.

        The second call is the one each drill makes inside its guard; the first,
        where a drill makes one (registering the original snapshot), runs as is.
        """
        calls = []

        def broken(*arguments, **keywords):
            calls.append(arguments)
            if len(calls) == 1 and original.__name__ == "register":
                return original(*arguments, **keywords)
            raise ValueError("defect")

        return broken

    @pytest.mark.parametrize(
        ("owner", "method", "drill"),
        [
            (incremental.Checkpoint, "bind", "rebind"),
            (lineage.Graph, "connect", "orphan"),
            (scmle.governance.registry.Sanction, "validate", "reject"),
            (scmle.data.readers.registry.Sources, "register", "mutate"),
        ],
    )
    def test_a_drill_counts_only_the_rejection_it_expects(
        self, tmp_path, monkeypatch, owner, method, drill
    ):
        monkeypatch.setattr(owner, method, self.defect(getattr(owner, method)))
        with pytest.raises(ValueError, match="defect") as caught:
            getattr(executor.Executor(root=tmp_path), drill)()
        assert not isinstance(caught.value, errors.ScmleError)
