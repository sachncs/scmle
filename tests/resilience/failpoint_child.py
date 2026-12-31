"""Child process for the resilience tests.

Usage:
    failpoint_child.py kill ROOT LABEL PHASE INDEX gate|plain
    failpoint_child.py hold ROOT MARKER RELEASE

`kill` runs the processor over the store at ROOT and kills itself with
SIGKILL at the named boundary. `hold` runs it with a transform that creates
MARKER and then waits until RELEASE exists, so the lock stays held.
"""

import pathlib
import sys
import time

import failpoints

from scmle.data.store import processing
from scmle.storage import objectstore

HOLD_SECONDS = 120


class FailpointChild:
    """The failpoint child helpers."""

    @staticmethod
    def kill_run(root, label, phase, index, gated):
        inner = objectstore.Disk(root)
        trigger = failpoints.Trigger(
            label, phase, index, failpoints.Failpoints.kill_process
        )
        store = failpoints.FailpointStore(inner, trigger)
        failpoints.Failpoints.processor(store, gated).run()

    @staticmethod
    def hold_run(root, marker, release):
        store = objectstore.Disk(root)

        def waiting(frame):
            pathlib.Path(marker).write_text("held", encoding="utf-8")
            deadline = time.monotonic() + HOLD_SECONDS
            while not pathlib.Path(release).exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("release never came")
                time.sleep(0.02)
            return failpoints.Failpoints.upper(frame)

        processor = processing.Processor(store, failpoints.CONTRACT, waiting)
        processor.run()

    @staticmethod
    def main(arguments):
        mode = arguments[0]
        if mode == "kill":
            root, label, phase, index, kind = arguments[1:6]
            FailpointChild.kill_run(
                root, label, phase, int(index), kind == "gate"
            )
        else:
            FailpointChild.hold_run(*arguments[1:4])
        return 0


if __name__ == "__main__":
    sys.exit(FailpointChild.main(sys.argv[1:]))
