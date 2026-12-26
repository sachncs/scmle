"""Golden tests: serving configuration from the environment.

`scmle/serving/` reads the service settings, the linger and the drain.
"""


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
