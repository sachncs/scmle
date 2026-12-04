"""How a column's values spell the target's classes (`hypotheses.forecast`).

A value spells a class when its text (`write`: a whole number without its
decimals) is the class's text. Only a column's distinct values are spelled,
and of a plain numeric column only those equal to a number some class's
text reads as, so a wide table of numbers is read without writing every
row as text; the codes are those of spelling every row.
"""

import re
from typing import Any

import numpy
import pandas

# The text `write` gives any number but NaN: an integer, a float's shortest
# repr (digits, a point, an exponent) or an infinity. `float` reads each
# back as the number it came from, so a class whose text does not match
# cannot be spelled by any number.
NUMBER = re.compile(r"-?(\d+(\.\d+)?(e[+-]\d+)?|inf)")


def write(value: Any) -> str:
    """Writes one value as text, a whole number without its decimals.

    Args:
        value: A value of a column or of the target.

    Returns:
        The text `spell` gives the value.
    """
    if isinstance(value, float | numpy.floating) and float(value).is_integer():
        return str(int(value))
    return str(value)


def recode(series: pandas.Series, lookup: dict[str, int]) -> numpy.ndarray:
    """The class code each value of a column spells, -1 for none.

    A column of one type, or of strings only, holds each value once among
    its distinct values, so only those are spelled; any other `object`
    column, whose distinct values may merge `1`, `1.0` and `True` (or a
    `None` and a NaN), which spell apart, is spelled row by row.

    Args:
        series: The column.
        lookup: Class code of each spelled class.

    Returns:
        One code per row.
    """
    codes, uniques = pandas.factorize(series, use_na_sentinel=False)
    if series.dtype == object and not all(isinstance(u, str) for u in uniques):
        rows = [lookup.get(write(value), -1) for value in series]
        return numpy.array(rows, dtype="int64")
    # As objects, the values are those `Series.map` hands `write` (a
    # narrow float widened to a Python float), so the text is the same.
    values = numpy.asarray(uniques, dtype=object)
    mapped = numpy.full(len(uniques), -1, dtype="int64")
    for index in spellable(uniques, series.dtype, lookup):
        mapped[index] = lookup.get(write(values[index]), -1)
    found: numpy.ndarray = mapped[codes]
    return found


def spellable(
    uniques: Any, dtype: Any, lookup: dict[str, int]
) -> numpy.ndarray:
    """The distinct values of a column that may spell a class.

    A number spells text that reads back as itself (`write`), so a plain
    numeric column's value can spell a class only when it equals the
    number some class's text reads as (`NUMBER`); the rest are not
    written. Only integers and 64-bit floats are read so; any other type
    has every distinct value written. A class
    spelled `nan` (which no comparison finds) and any other column read
    every value.

    Args:
        uniques: The column's distinct values.
        dtype: The column's type.
        lookup: Class code of each spelled class.

    Returns:
        Positions in `uniques` to spell.
    """
    plain = getattr(dtype, "kind", "") in "iu" or dtype == numpy.float64
    if not plain or "nan" in lookup:
        return numpy.arange(len(uniques))
    numbers = [float(text) for text in lookup if NUMBER.fullmatch(text)]
    return numpy.flatnonzero(numpy.isin(numpy.asarray(uniques), numbers))
