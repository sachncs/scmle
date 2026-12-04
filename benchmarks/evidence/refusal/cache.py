"""Real C14 tables, read offline from the local caches and pinned."""

from collections.abc import Callable
import gzip
import hashlib
import json
import pathlib
from typing import Any

import numpy
import pandas
from sklearn import datasets

from benchmarks.evidence.refusal import openml
from scmle.contracts import errors

# Rows kept of a large real table, so a run fits the short budget.
ROWS = 4000
# Largest table, in rows times features, the selection rule admits. Each of
# the `benchmarks.evidence.refusal.PARALLEL` runs holds the whole table as
# float64 before keeping `ROWS` rows: 20 million cells are 160 MB, about
# 640 MB for four runs and some 2 GB with pandas' copies, an eighth of a
# 16 GB laptop.
CELLS = 20_000_000


def cached(identifier: int) -> bool:
    """Whether an OpenML table is in scikit-learn's local cache.

    Args:
        identifier: The OpenML data id.

    Returns:
        True when its description file is cached.
    """
    home = pathlib.Path(datasets.get_data_home())
    folder = home / "openml" / "openml.org" / "api" / "v1" / "json" / "data"
    return (folder / f"{identifier}.gz").exists()


def pinned(identifier: int) -> str:
    """SHA-256 of a cached OpenML table's ARFF file as OpenML serves it.

    scikit-learn stores the file gzipped, compressing it itself when the
    server did not, so the digest is taken on the decompressed bytes.

    Args:
        identifier: The OpenML data id; its description and file must be
            cached.

    Returns:
        The hexadecimal digest.

    Raises:
        InputError: If the cache does not hold exactly one data file.
    """
    home = pathlib.Path(datasets.get_data_home()) / "openml" / "openml.org"
    description = home / "api" / "v1" / "json" / "data" / f"{identifier}.gz"
    found = json.loads(gzip.decompress(description.read_bytes()))
    number = found["data_set_description"]["file_id"]
    folder = home / "data" / "v1" / "download" / str(number)
    files = sorted(folder.iterdir()) if folder.is_dir() else []
    if len(files) != 1:
        raise errors.InputError(f"OpenML {identifier}: no single cached file")
    return hashlib.sha256(gzip.decompress(files[0].read_bytes())).hexdigest()


def fetch(identifier: int | str, rows: int = ROWS) -> pandas.DataFrame:
    """A real table from the local caches, without the network.

    Args:
        identifier: An OpenML data id, or the name of a scikit-learn
            `load_*` function such as `load_wine`.
        rows: Rows kept, drawn with a fixed seed, when the table is longer.

    Returns:
        The table, with categorical columns as text.

    Raises:
        InputError: If an OpenML table is not cached, or its file is not the
            one `openml.PINS` names.
    """
    if isinstance(identifier, str):
        bunch = getattr(datasets, identifier)(as_frame=True)
        frame: pandas.DataFrame = bunch.frame.copy()
    else:
        if not cached(identifier):
            raise errors.InputError(f"OpenML {identifier} is not cached")
        if pinned(identifier) != openml.PINS.get(identifier):
            raise errors.InputError(
                f"OpenML {identifier}: cached file differs from its pin"
            )
        bunch = datasets.fetch_openml(
            data_id=identifier, as_frame="auto", parser="auto"
        )
        loaded: pandas.DataFrame | None = bunch.frame
        frame = loaded if loaded is not None else pandas.DataFrame()
        if loaded is None:
            # A sparse ARFF file arrives as a matrix; it is made dense.
            frame = pandas.DataFrame(
                bunch.data.toarray(), columns=bunch.feature_names
            )
            frame[bunch.target_names[0]] = numpy.asarray(bunch.target)
        frame = frame.copy()
    for column in frame.select_dtypes("category").columns:
        frame[column] = frame[column].astype(object)
    if len(frame) > rows:
        frame = frame.sample(rows, random_state=0)
    return frame.reset_index(drop=True)


def table(
    identifier: int | str,
    target: Any,
    task: str,
    drop: tuple[str, ...] = (),
    **options: Any,
) -> Callable[[], tuple[pandas.DataFrame, Any, dict[str, Any]]]:
    """A builder of one real task.

    Args:
        identifier: As for `fetch`.
        target: The target column or columns.
        task: The task a practitioner would declare.
        drop: Columns a practitioner would remove first (known leaks).
        **options: Further `Project` arguments.

    Returns:
        A function returning the table, target and arguments; a regression
        or multi-output target stored as text is converted to numbers, and
        multi-label text labels to 0/1.
    """

    def build() -> tuple[pandas.DataFrame, Any, dict[str, Any]]:
        """Loads the table.

        Returns:
            The table, the target and the `Project` arguments.
        """
        frame = fetch(identifier).drop(columns=list(drop))
        names = [target] if isinstance(target, str) else list(target)
        for name in names:
            if task in ("regression", "multioutput"):
                frame[name] = pandas.to_numeric(frame[name])
            if task == "multilabel":
                text = frame[name].astype(str).str.upper()
                frame[name] = text.isin(["TRUE", "1"]).astype(int)
        settings = {"task": task, **options}
        if task == "ordinal":
            settings["order"] = sorted(
                frame[target].unique().tolist(), key=float
            )
        return frame, target, settings

    return build
