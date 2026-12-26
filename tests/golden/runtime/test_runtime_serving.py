"""Golden tests: serving configuration from the environment (deferred).

`scmle/serving/` is under active change, so these tests are written but
their expected files are not recorded yet; they skip until recorded.
"""

import pathlib

import pytest

DATA = pathlib.Path(__file__).parent / "data"


@pytest.mark.skipif(
    not any(DATA.glob("serving.TestSettings.*")),
    reason="deferred: scmle/serving/ is excluded from this recording",
)
class TestSettings:
    """`scmle.serving.runtime` reads its settings from the environment."""

    def test_settings(self, golden):
        from scmle.serving import runtime

        environs = {
            "empty": {},
            "tuned": {"SCMLE_THREADS": "4", "SCMLE_LINGER_SECONDS": "2.5"},
            "bad": {"SCMLE_LINGER_SECONDS": "x"},
        }
        golden.check(
            {
                name: {
                    "settings": golden.attempt(runtime.settings, environ),
                    "cadence": golden.attempt(runtime.cadence, environ),
                    "lingering": golden.attempt(runtime.lingering, environ),
                    "number": golden.attempt(
                        runtime.number, environ, "SCMLE_THREADS", 1.0
                    ),
                }
                for name, environ in environs.items()
            }
        )

    def test_healthcheck(self, golden):
        from scmle.serving import runtime

        golden.check(
            {
                "unreachable": golden.attempt(
                    runtime.healthcheck, {"SCMLE_PORT": "1"}
                ),
            }
        )
