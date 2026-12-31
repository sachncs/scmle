"""`Manifest`, the provenance and compatibility record of a bundle."""

from collections.abc import Mapping
import dataclasses
import hashlib
import logging
import pathlib
import platform
from typing import Any
from typing import Self

import pandas
import sklearn

import scmle
from scmle.artifacts.bundle import environment
from scmle.artifacts.bundle import layout
from scmle.contracts import errors

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Manifest:
    """Provenance and compatibility metadata of a bundle.

    Attributes:
        model: Selected model family.
        version: Version label of this bundle.
        metric: Optimized metric.
        format: Bundle format version.
        scmle: Framework version that built it.
        python: Python version that built it.
        sklearn: scikit-learn version that built it.
        pandas: pandas version that built it.
        files: SHA-256 per stored file.
        params: Hyperparameter overrides of the selected model.
        strategy: Data strategy of the selected candidate.
        threshold: Optimized binary decision threshold, if any.
        libraries: Versions of the installed libraries in `TRACKED_LIBRARIES`
            (numpy, scipy, joblib, lightgbm, xgboost, catboost, imblearn).
        calibration: Description of the probability calibration applied at
            inference, empty if none.
        tree: Whether the scmle source tree that built it matched `commit`:
            `clean`, `dirty` or `unknown` (see `Environment.state`).
        environment: Every distribution installed when the bundle was built
            (filled by `Bundle.create`, empty otherwise), by name, so the
            environment can be rebuilt.
        platform: Operating system and architecture that built it.
        seed: Random seed of the run that built it, if known.
        configuration: Hash of the run configuration that built it.
        dataset: Hash of the training data that built it.
        split: Fingerprint of the train and test split it was fitted on.
        commit: Git commit of the scmle source that built it; empty when
            scmle ran from an installed wheel, whose version names the code.
        threads: Thread count per math library loaded when it was built.
        blas: BLAS implementation in use when it was built.
    """

    model: str
    version: str
    metric: str
    format: int = layout.BUNDLE_FORMAT
    scmle: str = scmle.__version__
    python: str = dataclasses.field(default_factory=platform.python_version)
    sklearn: str = sklearn.__version__
    pandas: str = pandas.__version__
    files: dict[str, str] = dataclasses.field(default_factory=dict)
    params: dict[str, Any] = dataclasses.field(default_factory=dict)
    strategy: str = "default"
    threshold: float | None = None
    libraries: dict[str, str] = dataclasses.field(
        default_factory=environment.Environment.detect
    )
    calibration: str = ""
    # declared before the `environment` field, which shadows the module here
    tree: str = dataclasses.field(
        default_factory=lambda: environment.Environment.current().state()
    )
    environment: dict[str, str] = dataclasses.field(default_factory=dict)
    platform: str = ""
    seed: int | None = None
    configuration: str = ""
    dataset: str = ""
    split: str = ""
    commit: str = ""
    threads: dict[str, int] = dataclasses.field(default_factory=dict)
    blas: str = ""

    @classmethod
    def stamp(
        cls,
        model: str,
        version: str,
        metric: str,
        **fields: Any,
    ) -> Self:
        """Builds the manifest of a new bundle, with its build environment.

        Args:
            model: Selected model family.
            version: Bundle version label.
            metric: Optimized metric name.
            **fields: The other fields the run knows (`params`, `strategy`,
                `threshold`, `seed`, `configuration`, `dataset`, `split`).

        Returns:
            The manifest. It also records every installed distribution, the
            platform, the scmle commit and the math-library threads and BLAS
            in use (ML-10), read before the tracked libraries are imported.
        """
        threads, blas = environment.Environment.pools()
        return cls(
            model=model,
            version=version,
            metric=metric,
            environment=environment.Environment.inventory(),
            platform=platform.platform(),
            commit=environment.Environment.current().revision(),
            threads=threads,
            blas=blas,
            **fields,
        )

    @classmethod
    def admit(cls, stored: Mapping[str, Any]) -> Self:
        """Accepts a stored manifest of this build's bundle format.

        Args:
            stored: A `model_manifest.json` record.

        Returns:
            The manifest.

        Raises:
            ArtifactError: If the format is not this build's or the schema
                checksum is missing.
        """
        if stored.get("format") != layout.BUNDLE_FORMAT:
            logger.debug("refused bundle format %s", stored.get("format"))
            raise errors.ArtifactError(
                f"unsupported bundle format {stored.get('format')}: this "
                f"build reads format {layout.BUNDLE_FORMAT}. A bundle stores "
                "the module path and class name of the objects inside it, "
                "and those names changed, so a bundle written by an earlier "
                "build cannot be loaded; retrain and save it again"
            )
        info = cls.read(stored)
        if layout.SCHEMA_FILE not in info.files:
            raise errors.ArtifactError(
                "bundle is missing a schema checksum; re-export it with "
                f"bundle format {layout.BUNDLE_FORMAT}"
            )
        return info

    @staticmethod
    def checksum(path: pathlib.Path) -> str:
        """Returns the SHA-256 of a member file, streamed.

        Args:
            path: The file.

        Returns:
            The hex digest, as `files` records it.
        """
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def truncate(version: str) -> list[str]:
        """Returns the `[major, minor]` components of a version string.

        Args:
            version: A dotted version string.

        Returns:
            The first two dot-separated parts as strings (fewer if the version
            has fewer).
        """
        return version.split(".")[:2]

    @staticmethod
    def obstacles(record: Mapping[str, Any]) -> list[str]:
        """Lists why a bundle cannot be claimed rebuildable from its commit.

        A rebuild checks out the recorded commit, so it reproduces the bundle
        only when the tree that built it was clean at that commit. A dirty
        tree held code the commit lacks; an unknown one may have.

        Args:
            record: A stored manifest, as written by `Manifest.encode`.

        Returns:
            One message for a commit that is not a full commit id and one for
            a tree that is not recorded `clean`; empty when the build is clean
            at a known commit.
        """
        problems = []
        commit = str(record.get("commit", ""))
        if len(commit) != environment.COMMIT_LENGTH:
            problems.append("the commit that built the bundle is unknown")
        tree = record.get("tree", environment.UNKNOWN)
        if tree == environment.DIRTY:
            problems.append(
                "the source tree that built the bundle was dirty, so its "
                "commit does not hold the code that ran"
            )
        elif tree != environment.CLEAN:
            problems.append(
                "whether the source tree that built the bundle was clean is "
                "unknown, so its commit may not hold the code that ran"
            )
        return problems

    def lock(self) -> str:
        """Renders the build environment as a pinned requirements listing.

        Returns:
            Header comment lines (Python version, platform, framework version)
            followed by one `name==version` line per installed distribution.
        """
        header = [
            "# scmle environment lock",
            f"# python {self.python}",
            f"# platform {self.platform or 'unknown'}",
            f"# scmle {self.scmle}",
        ]
        pins = [
            f"{name}=={version}" for name, version in self.environment.items()
        ]
        return "\n".join([*header, *pins]) + "\n"

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-serializable mapping.

        Returns:
            A dict of all fields.
        """
        return dataclasses.asdict(self)

    @classmethod
    def read(cls, stored: Mapping[str, Any]) -> Self:
        """Reads a stored manifest.

        Args:
            stored: A `model_manifest.json` record.

        Returns:
            The manifest; a record without `tree` reads as `unknown`, never
            the running source state.
        """
        fields = dict(stored)
        fields.setdefault("tree", environment.UNKNOWN)
        return cls(**fields)

    def incompatibilities(self) -> list[str]:
        """Lists dependency mismatches with the running environment.

        Returns:
            One message per difference in the minor version of scikit-learn,
            Python, pandas or a library in `libraries` that is installed now;
            empty if all agree.
        """
        problems = []
        truncate = self.truncate
        if truncate(self.sklearn) != truncate(sklearn.__version__):
            problems.append(
                f"scikit-learn {self.sklearn} (installed {sklearn.__version__})"
            )
        running = platform.python_version()
        if truncate(self.python) != truncate(running):
            problems.append(f"python {self.python} (running {running})")
        if truncate(self.pandas) != truncate(pandas.__version__):
            problems.append(
                f"pandas {self.pandas} (installed {pandas.__version__})"
            )
        current = environment.Environment.detect()
        for library, built in sorted(self.libraries.items()):
            now = current.get(library)
            if now is not None and truncate(built) != truncate(now):
                problems.append(f"{library} {built} (installed {now})")
        return problems
