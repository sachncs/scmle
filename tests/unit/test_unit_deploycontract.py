"""Behaviour of the deployment spec, its references and runtime conformance."""

import dataclasses

import pytest

from scmle.contracts import errors
from scmle.deploy.contract import deployment
from scmle.deploy.contract import references
from scmle.deploy.contract import runtime

IMAGE = "sha256:" + "a" * 64
BUNDLE = "sha256:" + "b" * 64
OTHER = "sha256:" + "c" * 64


class Fake(runtime.Provider):
    provider = "fake"

    def __init__(self, seen, architectures=("amd64", "arm64")):
        self.seen = seen
        self.architectures = tuple(
            references.Architecture(a) for a in architectures
        )

    def support(self):
        return self.architectures

    def apply(self, spec):
        return self.seen

    def observe(self):
        return self.seen


class TestUnitDeploycontract:
    """The unit deploycontract tests."""

    @staticmethod
    def spec(**changes):
        values = {
            "version": "1.0",
            "environment": "staging",
            "image": references.Image(repository="repo/serve", digest=IMAGE),
            "bundle": references.Bundle(
                model="churn", version="3", digest=BUNDLE, signed=True
            ),
            "resources": deployment.Resources(
                requests=deployment.Quota(cpu=0.5, memory=256),
                limits=deployment.Quota(cpu=1.0, memory=512),
            ),
            "config": {"LOG_LEVEL": "info"},
            "secrets": (
                references.Secret(
                    name="API_TOKEN", source="env", locator="API_TOKEN_SOURCE"
                ),
                references.Secret(
                    name="EXTRA",
                    source="file",
                    locator="/run/x",
                    required=False,
                ),
            ),
        }
        values.update(changes)
        return deployment.Deployment(**values)

    @staticmethod
    def report(made, **changes):
        values = {
            "spec": made.digest(),
            "image": IMAGE,
            "digest": BUNDLE,
            "version": "3",
            "ready": True,
            "secrets": ("API_TOKEN",),
        }
        values.update(changes)
        return runtime.Runtime(**values)

    # ---- references ------------------------------------------------------------

    def test_reference_constants_are_the_documented_patterns(self):
        assert references.PRIVATE_KEY_MARKER == "-----BEGIN"
        assert references.Architecture.AMD64 == "amd64"
        assert references.Source.ENVIRONMENT == "env"
        assert [e.value for e in references.Environment] == [
            "local",
            "staging",
            "production",
        ]

    @pytest.mark.parametrize(
        "value",
        [
            IMAGE.upper(),
            "sha256:" + "a" * 63,
            "sha256:" + "a" * 65,
            "latest",
            5,
        ],
    )
    def test_require_digest_refuses_anything_but_a_sha256_digest(self, value):
        with pytest.raises(errors.ConfigError, match="f must be 'sha256:'"):
            references.Field(value=value, name="f").digest()

    def test_require_digest_returns_a_digest(self):
        assert references.Field(value=IMAGE, name="f").digest() == IMAGE

    def test_simple_accepts_names_up_to_128_characters(self):
        assert (
            references.Field(value="a" * 128, name="n").identifier()
            == "a" * 128
        )
        for bad in ("a" * 129, "-a", "", "a b", None):
            with pytest.raises(
                errors.ConfigError, match="n is not a valid name"
            ):
                references.Field(value=bad, name="n").identifier()

    @pytest.mark.parametrize(
        "value", [0, -1, True, float("inf"), float("nan"), "1"]
    )
    def test_require_positive_refuses_non_positive_or_odd_values(self, value):
        with pytest.raises(
            errors.ConfigError, match="x must be positive and finite"
        ):
            references.Field(value=value, name="x").positive()

    def test_require_positive_returns_small_positive_values(self):
        assert references.Field(value=1e-9, name="x").positive() == 1e-9
        assert references.Field(value=3, name="x").positive() == 3

    def test_an_image_reference_converts_and_sorts_architectures(self):
        image = references.Image(
            repository="repo", digest=IMAGE, architectures=("arm64", "amd64")
        )
        assert image.architectures == (
            references.Architecture.ARM64,
            references.Architecture.AMD64,
        )
        assert image.reference == f"repo@{IMAGE}"
        assert image.encode() == {
            "repository": "repo",
            "digest": IMAGE,
            "architectures": ["amd64", "arm64"],
        }
        assert references.Image.decode(image.encode()).encode() == (
            image.encode()
        )

    @pytest.mark.parametrize("architectures", [(), ("amd64", "amd64")])
    def test_an_image_needs_unique_architectures(self, architectures):
        with pytest.raises(errors.ConfigError, match="non-empty and unique"):
            references.Image(
                repository="repo", digest=IMAGE, architectures=architectures
            )

    def test_an_image_with_an_unknown_architecture_is_a_value_error(self):
        with pytest.raises(ValueError):
            references.Image(
                repository="repo", digest=IMAGE, architectures=("s390x",)
            )

    def test_a_bundle_reference_validates_and_round_trips(self):
        bundle = references.Bundle(
            model="churn", version="1.2+b", digest=BUNDLE, signed=False
        )
        assert bundle.encode() == {
            "model": "churn",
            "version": "1.2+b",
            "digest": BUNDLE,
            "signed": False,
        }
        assert references.Bundle.decode(bundle.encode()) == bundle
        with pytest.raises(
            errors.ConfigError, match=r"bundle\.version is not valid"
        ):
            references.Bundle(
                model="churn", version="-1", digest=BUNDLE, signed=True
            )
        with pytest.raises(errors.ConfigError, match=r"bundle\.signed must be"):
            references.Bundle(
                model="churn", version="1", digest=BUNDLE, signed=1
            )
        with pytest.raises(errors.ConfigError, match=r"bundle\.digest"):
            references.Bundle(
                model="churn", version="1", digest="sha256:x", signed=True
            )

    @pytest.mark.parametrize(
        ("source", "locator", "message"),
        [
            ("env", "", "locator must be a plain reference"),
            ("env", " PAD", "locator must be a plain reference"),
            ("env", "A\nB", "locator must be a plain reference"),
            ("env", "A=B", "locator must be a plain reference"),
            ("store", "-----BEGIN key", "locator must be a plain reference"),
            ("env", "lower", "env locator must be a variable name"),
            ("file", "relative/path", "file locator must be an absolute path"),
            ("store", "bad name", "locator is not a valid name"),
        ],
    )
    def test_a_secret_reference_refuses_inline_or_unsuitable_locators(
        self, source, locator, message
    ):
        with pytest.raises(errors.ConfigError, match=message):
            references.Secret(name="TOKEN", source=source, locator=locator)

    def test_a_secret_name_must_be_an_upper_case_variable(self):
        with pytest.raises(errors.ConfigError, match="upper-case variable"):
            references.Secret(name="token", source="env", locator="TOKEN")

    def test_a_secret_reference_round_trips_and_defaults_to_required(self):
        made = references.Secret(
            name="TOKEN", source="store", locator="vault/path-1"
        )
        assert made.source is references.Source.STORE
        assert made.encode() == {
            "name": "TOKEN",
            "source": "store",
            "locator": "vault/path-1",
            "required": True,
        }
        record = {"name": "TOKEN", "source": "file", "locator": "/a"}
        assert references.Secret.decode(record).required is True

    # ---- deployment ------------------------------------------------------------

    def test_deployment_constants_are_the_documented_values(self):
        assert deployment.SPEC_FORMAT == 2
        assert deployment.PORT_LIMIT == 65536
        assert deployment.TRUSTED_VARIABLE == "SCMLE_TRUSTED"
        assert deployment.ENVIRONMENT_VARIABLE == "SCMLE_ENV"
        assert "KEY" in deployment.SECRET_WORDS

    @pytest.mark.parametrize(
        ("requests", "limits", "message"),
        [
            (
                (2.0, 256),
                (1.0, 512),
                "limits.cpu must be at least requests.cpu",
            ),
            ((0.5, 600), (1.0, 512), "limits.memory must be at least"),
            ((0, 256), (1.0, 512), "resources.requests.cpu must be positive"),
            ((0.5, 256), (1.0, 0), "resources.limits.memory must be positive"),
        ],
    )
    def test_resources_limits_must_dominate_requests(
        self, requests, limits, message
    ):
        with pytest.raises(errors.ConfigError, match=message):
            deployment.Resources(
                requests=deployment.Quota(
                    **dict(zip(("cpu", "memory"), requests, strict=False))
                ),
                limits=deployment.Quota(
                    **dict(zip(("cpu", "memory"), limits, strict=False))
                ),
            )

    def test_resources_equal_to_requests_are_allowed_and_round_trip(self):
        made = deployment.Resources(
            requests=deployment.Quota(cpu=1.0, memory=512),
            limits=deployment.Quota(cpu=1.0, memory=512),
        )
        assert made.encode() == {
            "requests": {"cpu": 1.0, "memory": 512},
            "limits": {"cpu": 1.0, "memory": 512},
            "scratch": 64,
            "immutable": True,
            "rootless": True,
            "concurrency": 8,
        }
        assert deployment.Resources.decode(made.encode()) == made

    @pytest.mark.parametrize(
        "changes",
        [{"immutable": False}, {"rootless": False}],
    )
    def test_resources_need_isolation(self, changes):
        with pytest.raises(
            errors.ConfigError, match="runs non-root on a read-only"
        ):
            deployment.Resources(
                requests=deployment.Quota(cpu=1.0, memory=1),
                limits=deployment.Quota(cpu=1.0, memory=1),
                **changes,
            )

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"liveness": "live"}, "health.liveness must start with '/'"),
            ({"readiness": "ready"}, "health.readiness must start with '/'"),
            ({"readiness": "/livez"}, "must be different endpoints"),
            ({"timeout": 10.5}, "probe timeout exceeds the probe period"),
            ({"threshold": 0}, "health.threshold must be positive"),
            ({"grace": -1}, "health.grace must be positive"),
        ],
    )
    def test_probes_refuse_bad_paths_and_timings(self, changes, message):
        with pytest.raises(errors.ConfigError, match=message):
            deployment.Probes(**changes)

    def test_probes_allow_a_timeout_equal_to_the_period(self):
        made = deployment.Probes(timeout=10.0)
        assert deployment.Probes.decode(made.encode()) == made
        assert made.encode()["liveness"] == "/livez"

    def test_canonize_is_compact_sorted_ascii_json(self):
        assert (
            deployment.Deployment.canonize({"b": 1, "a": "é"})
            == b'{"a":"\\u00e9","b":1}'
        )

    @pytest.mark.parametrize(
        ("config", "message"),
        [
            ({"lower": "x"}, "config key 'lower' is not valid"),
            ({"LEVEL": 1}, "config LEVEL must be text"),
            ({"DB_PASSWORD": "x"}, "config DB_PASSWORD looks like a secret"),
            ({"API_KEY": "x"}, "looks like a secret"),
            ({"CERT": "-----BEGIN RSA"}, "config CERT holds key material"),
        ],
    )
    def test_nonsecret_refuses_secrets_in_config(self, config, message):
        with pytest.raises(errors.ConfigError, match=message):
            self.spec(config=config)

    def test_a_deployment_sorts_its_config_and_round_trips(self):
        made = self.spec(config={"ZED": "1", "ALPHA": "2"})
        assert list(made.config) == ["ALPHA", "ZED"]
        record = made.encode()
        assert record["format"] == 2
        assert [s["name"] for s in record["secrets"]] == ["API_TOKEN", "EXTRA"]
        assert record["port"] == 8000
        assert deployment.Deployment.decode(record) == made

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"version": "-bad"}, "version is not valid"),
            ({"port": 0}, "port must be between 1 and 65535"),
            ({"port": 65536}, "port must be between 1 and 65535"),
            (
                {
                    "secrets": (
                        references.Secret(name="A", source="env", locator="B"),
                        references.Secret(name="A", source="env", locator="C"),
                    )
                },
                "secret names must be unique",
            ),
            (
                {
                    "config": {"API_TOKEN": "x"},
                },
                "looks like a secret",
            ),
            (
                {
                    "config": {"LEVEL": "1"},
                    "secrets": (
                        references.Secret(
                            name="LEVEL", source="env", locator="B"
                        ),
                    ),
                },
                "names are both config and secret: LEVEL",
            ),
        ],
    )
    def test_a_deployment_refuses_invalid_specs(self, changes, message):
        with pytest.raises(errors.ConfigError, match=message):
            self.spec(**changes)

    def test_ports_at_the_edges_are_accepted(self):
        assert self.spec(port=1).port == 1
        assert self.spec(port=65535).port == 65535

    def test_production_needs_a_signed_untrusted_bundle(self):
        unsigned = references.Bundle(
            model="churn", version="3", digest=BUNDLE, signed=False
        )
        with pytest.raises(
            errors.ConfigError, match="requires a signed bundle"
        ):
            self.spec(environment="production", bundle=unsigned)
        with pytest.raises(
            errors.ConfigError, match="requires a signed bundle"
        ):
            self.spec(bundle=unsigned, config={"SCMLE_ENV": "production"})
        with pytest.raises(
            errors.ConfigError, match="SCMLE_TRUSTED=1 is refused"
        ):
            self.spec(environment="production", config={"SCMLE_TRUSTED": "1"})
        assert (
            self.spec(bundle=unsigned, config={"SCMLE_TRUSTED": "1"}).bundle
            == unsigned
        )
        assert self.spec(
            environment="production", config={"SCMLE_TRUSTED": "0"}
        )

    def test_a_newer_spec_format_is_refused(self):
        # Enforces website/src/pages/docs/api-stability.astro:35.
        record = self.spec().encode()
        record["format"] = 3
        with pytest.raises(
            errors.ConfigError, match="unsupported deployment spec format 3"
        ):
            deployment.Deployment.decode(record)

    # ---- runtime ---------------------------------------------------------------

    def test_a_runtime_report_needs_digests(self):
        with pytest.raises(errors.ConfigError, match=r"report\.spec_digest"):
            self.report(self.spec(), spec="x")
        with pytest.raises(errors.ConfigError, match=r"report\.image_digest"):
            self.report(self.spec(), image="x")
        with pytest.raises(errors.ConfigError, match=r"report\.bundle_digest"):
            self.report(self.spec(), digest="x")

    def test_a_conforming_report_has_no_problems(self):
        made = self.spec()
        assert self.report(made).audit(made) == []
        exact = self.report(made, memory=512, limit=1.0)
        assert exact.diff(made) == []

    def test_divergences_list_identity_differences_in_order(self):
        made = self.spec()
        seen = self.report(
            made,
            spec=OTHER,
            image=OTHER,
            digest=OTHER,
            version="4",
            ready=False,
        )
        assert seen.divergences(made) == [
            "runtime was started from a different spec",
            f"image digest {OTHER} != {IMAGE}",
            f"bundle digest {OTHER} != {BUNDLE}",
            "model version differs from the spec",
            "service is not ready",
        ]

    def test_mounts_list_missing_and_undeclared_secrets(self):
        made = self.spec()
        assert self.report(made, secrets=("ZZ", "AA")).mounts(made) == [
            "required secrets not mounted: API_TOKEN",
            "undeclared secrets mounted: AA, ZZ",
        ]
        optional = self.report(made, secrets=("API_TOKEN", "EXTRA"))
        assert optional.mounts(made) == []

    def test_diff_lists_isolation_and_limit_differences(self):
        made = self.spec()
        seen = self.report(
            made,
            immutable=False,
            unprivileged=False,
            memory=513,
            limit=1.01,
        )
        assert seen.diff(made) == [
            "root filesystem is writable",
            "container runs as root",
            "memory limit exceeds the spec",
            "cpu limit exceeds the spec",
        ]

    def test_a_provider_deploys_a_conforming_spec(self):
        made = self.spec()
        assert Fake(self.report(made)).deploy(made) == self.report(made)

    def test_a_provider_refuses_an_architecture_it_cannot_run(self):
        made = self.spec()
        with pytest.raises(errors.ConfigError, match="fake cannot run arm64"):
            Fake(self.report(made), ("amd64",)).deploy(made)
        anonymous = Fake(self.report(made), ("amd64",))
        anonymous.provider = ""
        with pytest.raises(
            errors.ConfigError, match="adapter cannot run arm64"
        ):
            anonymous.deploy(made)

    def test_a_provider_refuses_a_report_that_does_not_conform(self):
        made = self.spec()
        with pytest.raises(errors.ArtifactError) as caught:
            Fake(self.report(made, ready=False)).deploy(made)
        assert str(caught.value) == (
            "deployment does not match its spec: service is not ready"
        )
        assert caught.value.details == {"problems": ["service is not ready"]}

    def test_a_runtime_report_defaults_to_isolation(self):
        made = self.report(self.spec())
        assert made.immutable is True
        assert made.unprivileged is True
        assert made.memory is None
        assert dataclasses.replace(made, ready=False).ready is False
