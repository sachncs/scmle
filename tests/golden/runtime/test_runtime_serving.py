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
                    "settings": golden.attempt(
                        runtime.Settings(environ=environ).service
                    ),
                    "cadence": golden.attempt(
                        lambda e: (
                            runtime.Settings(environ=e).cadence().encode()
                        ),
                        environ,
                    ),
                    "lingering": golden.attempt(
                        runtime.Settings(environ=environ).lingering
                    ),
                    "number": golden.attempt(
                        runtime.Settings(environ=environ).number,
                        "SCMLE_THREADS",
                        1.0,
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
                    runtime.Settings(environ={"SCMLE_PORT": "1"}).healthcheck
                ),
            }
        )
