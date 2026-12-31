"""Behaviour of capability declarations, the catalog and the registry."""

import json

import pytest

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.contracts.capabilities import axes
from scmle.contracts.capabilities import catalog
from scmle.contracts.capabilities import declarations
from scmle.contracts.capabilities import registry

ENOUGH = declarations.Environment(
    extras=frozenset({"core"}),
    cores=2,
    memory=4.0,
    disk=1.0,
)


class TestUnitCapabilities:
    """The unit capabilities tests."""

    @staticmethod
    def coordinate(**changes):
        values = {
            "modality": axes.Modality.TABULAR,
            "task": tasks.Task.BINARY,
            "family": "tree",
            "evaluation": axes.Evaluation.CALIBRATED,
            "uncertainty": axes.Uncertainty.NONE,
            "fairness": axes.Fairness.NONE,
            "explainability": axes.Explainability.GLOBAL,
            "inference": axes.Inference.LIBRARY,
        }
        values.update(changes)
        return declarations.Coordinate(**values)

    @staticmethod
    def capability(status=axes.Status.SUPPORTED, **changes):
        values = {
            "key": TestUnitCapabilities.coordinate(),
            "status": status,
            "extras": ("core",),
            "resources": declarations.Resources(cores=2, memory=4.0, disk=1.0),
            "modes": ("fails",),
            "links": ("tests/x.py",),
        }
        values.update(changes)
        return declarations.Capability(**values)

    @staticmethod
    def family(**changes):
        values = {
            "family": "tree",
            "status": axes.Status.EXPERIMENTAL,
            "modalities": (axes.Modality.TABULAR,),
            "extras": ("core",),
            "resources": declarations.Resources(),
            "modes": ("fails",),
        }
        values.update(changes)
        return declarations.Declaration(**values)

    # ---- declarations ----------------------------------------------------------

    def test_resources_are_stored_in_single_words(self):
        made = declarations.Resources(rows=10, notes=("b", "a", "b"))
        assert made.notes == ("a", "b")
        assert made.encode() == {
            "cpu": 1,
            "memory": 1.0,
            "disk": 0.0,
            "gpu": False,
            "network": False,
            "rows": 10,
            "notes": ["a", "b"],
        }

    @pytest.mark.parametrize(
        ("changes", "error", "message"),
        [
            ({"cores": 1.5}, errors.KindError, "cpu_cores must be an integer"),
            ({"cores": 0}, errors.InputError, "cpu_cores must be at least 1"),
            (
                {"memory": 0.0},
                errors.InputError,
                "memory_gb must be greater than 0",
            ),
            ({"memory": float("inf")}, errors.InputError, "memory_gb must be"),
            ({"disk": -0.1}, errors.InputError, "disk_gb must not be negative"),
            ({"disk": float("nan")}, errors.InputError, "disk_gb must not be"),
            ({"rows": 0}, errors.InputError, "max_rows must be at least 1"),
            (
                {"notes": (" ",)},
                errors.InputError,
                "resource notes must not be empty",
            ),
        ],
    )
    def test_resources_refuse_impossible_assumptions(
        self, changes, error, message
    ):
        with pytest.raises(error, match=message):
            declarations.Resources(**changes)

    def test_resources_accept_their_edges(self):
        made = declarations.Resources(cores=1, disk=0.0, rows=1)
        assert made.rows == 1

    def test_a_coordinate_dumps_every_dimension(self):
        assert self.coordinate().encode() == {
            "modality": "tabular",
            "task": "binary_classification",
            "family": "tree",
            "evaluation": "calibrated",
            "uncertainty": "none",
            "fairness": "none",
            "explainability": "global",
            "inference": "library",
        }

    @pytest.mark.parametrize(
        ("changes", "error", "message"),
        [
            (
                {"modality": "tabular"},
                errors.KindError,
                "modality must be Modality",
            ),
            ({"task": "binary"}, errors.KindError, "task must be Task"),
            (
                {"inference": "library"},
                errors.KindError,
                "inference must be Inference",
            ),
            (
                {"family": 3},
                errors.KindError,
                "model_family must be a string",
            ),
            ({"family": ""}, errors.InputError, "must not be empty"),
            ({"family": "Tree"}, errors.InputError, "must be lowercase"),
            ({"family": " tree"}, errors.InputError, "must be lowercase"),
        ],
    )
    def test_a_coordinate_refuses_loose_values(self, changes, error, message):
        with pytest.raises(error, match=message):
            self.coordinate(**changes)

    def test_a_family_declaration_canonicalizes_its_lists(self):
        made = self.family(
            modalities=(
                axes.Modality.TEXT,
                axes.Modality.IMAGE,
                axes.Modality.TEXT,
            ),
            extras=("b", "a", "a"),
            limitations=("z", "y"),
        )
        assert made.modalities == (axes.Modality.IMAGE, axes.Modality.TEXT)
        assert made.extras == ("a", "b")
        assert made.encode() == {
            "family": "tree",
            "status": "experimental",
            "modalities": ["image", "text"],
            "extras": ["a", "b"],
            "resources": declarations.Resources().encode(),
            "failures": ["fails"],
            "links": [],
            "limitations": ["y", "z"],
        }
        assert made.accommodates(axes.Modality.TEXT)
        assert not made.accommodates(axes.Modality.TABULAR)
        with pytest.raises(errors.KindError, match="modality must be Modality"):
            made.accommodates("text")

    @pytest.mark.parametrize(
        ("changes", "error", "message"),
        [
            (
                {"family": 1},
                errors.KindError,
                "model_family must be a string",
            ),
            ({"family": ""}, errors.InputError, "must be lowercase"),
            ({"family": "Tree"}, errors.InputError, "must be lowercase"),
            (
                {"status": "experimental"},
                errors.KindError,
                "status must be Status",
            ),
            (
                {"resources": {}},
                errors.KindError,
                "resources must be Resources",
            ),
            ({"modalities": ()}, errors.InputError, "at least one value"),
            ({"modalities": ("tabular",)}, errors.KindError, "Modality values"),
            (
                {"modes": ("",)},
                errors.InputError,
                "failure_modes must contain",
            ),
            (
                {"limitations": (1,)},
                errors.InputError,
                "limitations must contain",
            ),
        ],
    )
    def test_a_family_declaration_refuses_bad_values(
        self, changes, error, message
    ):
        with pytest.raises(error, match=message):
            self.family(**changes)

    def test_an_environment_records_what_was_observed(self):
        made = declarations.Environment(extras={"a"}, cores=1, memory=0.0)
        assert made.extras == frozenset({"a"})
        assert made.available is None
        with pytest.raises(errors.InputError, match="non-empty strings"):
            declarations.Environment(extras={""})
        with pytest.raises(
            errors.InputError, match="cpu_cores must be at least 1"
        ):
            declarations.Environment(cores=0)
        with pytest.raises(errors.InputError, match="memory_gb must be finite"):
            declarations.Environment(memory=-1.0)
        with pytest.raises(errors.InputError, match="disk_gb must be finite"):
            declarations.Environment(disk=float("inf"))

    def test_a_reason_dumps_its_fields(self):
        assert declarations.Reason(
            code="c", message="m", expected=1, observed=2
        ).encode() == {
            "code": "c",
            "message": "m",
            "expected": 1,
            "observed": 2,
        }
        assert (
            declarations.Reason(code="c", message="m").encode()["expected"]
            is None
        )

    def test_a_capability_keeps_its_declaration_order_and_dumps(self):
        made = self.capability(limitations=["b", "a"])
        assert made.limitations == ("b", "a")
        record = made.encode()
        assert record["key"]["family"] == "tree"
        assert record["status"] == "supported"
        assert record["extras"] == ["core"]
        assert record["failures"] == ["fails"]
        assert record["links"] == ["tests/x.py"]
        assert record["resources"]["cpu"] == 2

    @pytest.mark.parametrize(
        ("changes", "error", "message"),
        [
            ({"key": {}}, errors.KindError, "key must be Coordinate"),
            (
                {"status": "supported"},
                errors.KindError,
                "status must be Status",
            ),
            (
                {"resources": None},
                errors.KindError,
                "resources must be Resources",
            ),
            ({"modes": ()}, errors.InputError, "at least one value"),
            (
                {"extras": (" ",)},
                errors.InputError,
                "required_extras must",
            ),
            (
                {"links": ()},
                errors.InputError,
                "must declare evidence_links",
            ),
        ],
    )
    def test_a_capability_refuses_incomplete_declarations(
        self, changes, error, message
    ):
        # Enforces website/src/pages/docs/capabilities.astro:139.
        with pytest.raises(error, match=message):
            self.capability(**changes)

    def test_an_experimental_capability_may_lack_evidence(self):
        made = self.capability(axes.Status.EXPERIMENTAL, links=())
        assert made.links == ()

    def test_the_default_families_cover_the_transformer_families(self):
        names = [d.family for d in declarations.FAMILIES]
        assert names == [f.value for f in axes.Family]
        assert declarations.UnsupportedError.category == "capability"
        assert issubclass(declarations.UnsupportedError, errors.ConfigError)

    # ---- catalog ---------------------------------------------------------------

    def test_a_catalog_refuses_duplicates_and_wrong_types(self):
        made = catalog.Catalog([self.capability()], [self.family()])
        with pytest.raises(
            errors.ConfigError, match="capability already registered"
        ):
            made.register(self.capability())
        with pytest.raises(
            errors.ConfigError, match="model family already registered: tree"
        ):
            made.enroll(self.family())
        with pytest.raises(
            errors.KindError, match="capability must be Capability"
        ):
            made.register({})
        with pytest.raises(errors.KindError, match="declaration must be"):
            made.enroll({})
        with pytest.raises(
            errors.KindError, match="model_family must be a string"
        ):
            made.find(1)
        with pytest.raises(
            errors.KindError, match="environment must be Environment"
        ):
            made.bind({})

    def test_a_catalog_lists_in_a_deterministic_order(self):
        second = self.capability(key=self.coordinate(family="boost"))
        made = catalog.Catalog(
            [self.capability(), second],
            [self.family(), self.family(family="alpha")],
        )
        assert [c.key.family for c in made.catalogue()] == ["boost", "tree"]
        assert [d.family for d in made.inventory()] == [
            "alpha",
            "tree",
        ]
        assert made.find("tree").status is axes.Status.EXPERIMENTAL
        assert made.find("none") is None
        assert made.environment is None

    def test_audit_passes_a_capable_environment(self):
        made = catalog.Catalog()
        assert made.audit(self.capability(), ENOUGH) == ()
        assert made.audit(self.capability(), None) == ()

    def test_audit_lists_missing_extras_and_short_resources(self):
        made = catalog.Catalog()
        poor = declarations.Environment(
            extras=frozenset({"z"}),
            cores=1,
            memory=3.9,
            disk=None,
        )
        found = made.audit(self.capability(), poor)
        assert [r.code for r in found] == [
            "missing_extra",
            "insufficient_cpu_cores",
            "insufficient_memory_gb",
            "unknown_disk_gb",
        ]
        assert found[0].expected == ["core"]
        assert found[0].observed == ["z"]
        assert (found[1].expected, found[1].observed) == (2, 1)
        assert found[3].message == "disk_gb is required to verify resources"

    def test_audit_checks_gpu_and_network_only_when_required(self):
        made = catalog.Catalog()
        needs = self.capability(
            extras=(),
            resources=declarations.Resources(required=True, network=True),
        )
        unknown = declarations.Environment(cores=1, memory=1.0, disk=0.0)
        assert [r.code for r in made.audit(needs, unknown)] == [
            "unknown_gpu_available",
            "unknown_network_available",
        ]
        absent = declarations.Environment(
            cores=1,
            memory=1.0,
            disk=0.0,
            available=False,
            online=False,
        )
        found = made.audit(needs, absent)
        assert [r.code for r in found] == [
            "missing_gpu_available",
            "missing_network_available",
        ]
        assert found[0].message == "declared GPU resource is unavailable"
        present = declarations.Environment(
            cores=1,
            memory=1.0,
            disk=0.0,
            available=True,
            online=True,
        )
        assert made.audit(needs, present) == ()
        plain = self.capability(extras=(), resources=declarations.Resources())
        assert made.audit(plain, unknown) == ()

    def test_audit_checks_a_row_limit_without_an_environment(self):
        made = catalog.Catalog()
        limited = self.capability(resources=declarations.Resources(rows=100))
        assert [r.code for r in made.audit(limited, None)] == [
            "unknown_row_count"
        ]
        assert made.audit(limited, None, 100) == ()
        over = made.audit(limited, None, 101)
        assert [(r.code, r.expected, r.observed) for r in over] == [
            ("row_limit_exceeded", 100, 101)
        ]

    def test_audit_uses_the_bound_environment_and_checks_types(self):
        made = catalog.Catalog()
        made.bind(declarations.Environment(cores=1, memory=1.0, disk=0.0))
        assert (
            next(r.code for r in made.audit(self.capability(), None))
            == "missing_extra"
        )
        with pytest.raises(
            errors.KindError, match="capability must be Capability"
        ):
            made.audit({}, None)
        with pytest.raises(
            errors.KindError, match="environment must be Environment"
        ):
            made.audit(self.capability(), {})

    # ---- registry --------------------------------------------------------------

    def test_a_seeded_registry_holds_the_default_families(self):
        made = registry.Registry.seed()
        assert made.find("jepa").status is axes.Status.EXPERIMENTAL
        assert made.catalogue() == ()

    def test_a_registered_supported_capability_crosses_the_boundary(self):
        made = registry.Registry([self.capability()])
        assert made.diagnose(self.coordinate()) == ()
        assert (
            made.require(self.coordinate(), environment=ENOUGH)
            is made.records[self.coordinate()]
        )

    def test_an_unregistered_key_is_refused_with_its_diagnostics(self):
        made = registry.Registry.seed()
        key = self.coordinate(family="vision_transformer")
        found = made.diagnose(key)
        assert [r.code for r in found] == [
            "missing_declaration",
            "model_family_modality_unsupported",
            "model_family_status_not_allowed",
        ]
        assert found[0].observed == {"model_family_status": "extension-only"}
        assert found[1].expected == ["image", "video"]
        assert found[2].expected == ["supported"]
        with pytest.raises(declarations.UnsupportedError) as caught:
            made.require(key)
        assert str(caught.value).startswith(
            "unsupported capability before training: no declaration exists"
        )
        details = caught.value.details
        assert details["status"] == "unsupported"
        assert details["key"] == key.encode()
        assert len(details["diagnostics"]) == 3
        assert details["registered_keys"] == []

    def test_an_unknown_family_only_lacks_a_declaration(self):
        found = registry.Registry().diagnose(self.coordinate(family="mystery"))
        assert [r.code for r in found] == ["missing_declaration"]
        assert found[0].observed == {"model_family_status": None}

    def test_a_family_in_an_allowed_status_and_modality_adds_nothing(self):
        made = registry.Registry.seed()
        key = self.coordinate(family="jepa")
        found = made.diagnose(key, {axes.Status.EXPERIMENTAL})
        assert [r.code for r in found] == ["missing_declaration"]

    def test_an_experimental_capability_needs_an_explicit_status(self):
        made = registry.Registry([self.capability(axes.Status.EXPERIMENTAL)])
        found = made.diagnose(self.coordinate())
        assert [r.code for r in found] == ["status_not_allowed"]
        assert found[0].message == (
            "registered as experimental; accepted statuses do not include it"
        )
        assert found[0].expected == ["supported"]
        allowed = {axes.Status.EXPERIMENTAL}
        assert (
            made.require(self.coordinate(), allowed).status
            is axes.Status.EXPERIMENTAL
        )

    def test_diagnose_checks_resources_and_row_limits(self):
        made = registry.Registry([self.capability()])
        poor = declarations.Environment(cores=1, memory=1.0, disk=0.0)
        codes = [
            r.code for r in made.diagnose(self.coordinate(), environment=poor)
        ]
        assert codes[0] == "missing_extra"
        limited = registry.Registry(
            [self.capability(resources=declarations.Resources(rows=5))]
        )
        assert [r.code for r in limited.diagnose(self.coordinate())] == [
            "unknown_row_count"
        ]
        assert limited.diagnose(self.coordinate(), rows=5) == ()
        assert made.diagnose(self.coordinate(), rows=10**9) == ()
        with pytest.raises(
            declarations.UnsupportedError, match="exceeds capability row"
        ):
            limited.require(self.coordinate(), rows=6)

    def test_diagnose_checks_argument_types(self):
        made = registry.Registry()
        with pytest.raises(errors.KindError, match="key must be Coordinate"):
            made.diagnose({})
        with pytest.raises(
            errors.KindError, match="environment must be Environment"
        ):
            made.diagnose(self.coordinate(), environment={})
        with pytest.raises(
            errors.KindError, match="allowed_statuses must contain"
        ):
            made.diagnose(self.coordinate(), ["supported"])

    def test_a_registry_dumps_canonical_json(self):
        made = registry.Registry([self.capability()], [self.family()])
        record = made.encode()
        assert record["schema_version"] == 2
        assert record["model_families"][0]["family"] == "tree"
        assert record["capabilities"][0]["key"]["family"] == "tree"
        text = made.canonize()
        assert made.canonize() == text
        assert json.loads(text) == record
        assert " " not in text.replace("tests/x.py", "")

    def test_refuse_always_raises_with_the_registered_keys(self):
        made = registry.Registry([self.capability()])
        with pytest.raises(declarations.UnsupportedError) as caught:
            made.refuse(self.coordinate(family="x"), "because")
        assert "because; key=" in str(caught.value)
        assert caught.value.details["registered_keys"] == [
            self.coordinate().encode()
        ]
        assert caught.value.details["diagnostics"] == []
