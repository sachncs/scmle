"""Behavioural tests for delimited text reading and table interchange."""

import bz2
import codecs
import gzip
import lzma
import zipfile

import pandas
import pyarrow
import pytest

from scmle.contracts import errors
from scmle.data.readers import delimited
from scmle.data.readers import interchange


class TestUnitDelimited:
    """The unit delimited tests."""

    def test_inflate_decompresses_by_suffix(self, tmp_path):
        payload = b"a,b\n1,2\n"
        for suffix, pack in (
            (".gz", gzip.compress),
            (".bz2", bz2.compress),
            (".xz", lzma.compress),
            (".csv", bytes),
        ):
            path = tmp_path / f"t{suffix}"
            path.write_bytes(pack(payload))
            assert delimited.Payload.inflate(path).data == payload
        upper = tmp_path / "t.GZ"
        upper.write_bytes(gzip.compress(payload))
        assert delimited.Payload.inflate(upper).data == payload

    def test_inflate_reads_a_single_member_zip(self, tmp_path):
        path = tmp_path / "t.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("folder/", "")
            archive.writestr("folder/t.csv", "a\n1\n")
        assert delimited.Payload.inflate(path).data == b"a\n1\n"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("a.csv", "a\n")
            archive.writestr("b.csv", "b\n")
        with pytest.raises(errors.InputError, match="one file, found 2"):
            delimited.Payload.inflate(path)

    def test_decode_honours_marks_and_stated_encodings(self):
        assert delimited.Payload(data=codecs.BOM_UTF8 + b"a").decode() == "a"
        assert delimited.Payload(data="ab".encode("utf-16")).decode() == "ab"
        assert delimited.Payload(data="ab".encode("utf-32")).decode() == "ab"
        assert (
            delimited.Payload(
                data=codecs.BOM_UTF16_BE + "a".encode("utf-16-be")
            ).decode()
            == "a"
        )
        assert (
            delimited.Payload(data="é".encode("latin-1")).decode("latin-1")
            == "é"
        )
        assert delimited.Payload(data="café".encode()).decode() == "café"
        with pytest.raises(errors.InputError, match="cannot decode as ascii"):
            delimited.Payload(data="é".encode()).decode("ascii")
        with pytest.raises(errors.InputError, match="cannot decode as nope"):
            delimited.Payload(data=b"a").decode("nope")

    def test_decode_falls_back_to_cp1252_only_when_plausible(self):
        assert delimited.Payload(
            data="café, Ångström".encode("cp1252")
        ).decode() == ("café, Ångström")
        assert (
            delimited.Payload(data="price €5".encode("cp1252")).decode()
            == "price €5"
        )
        with pytest.raises(errors.InputError, match="NUL bytes"):
            delimited.Payload(data=b"a\x00b").decode()
        with pytest.raises(errors.InputError, match="neither UTF-8"):
            delimited.Payload(data="中文".encode("gbk")).decode()
        with pytest.raises(errors.InputError, match="cannot decode as cp1252"):
            delimited.Payload(data=b"\x81\xff").decode()

    def test_plausible_limits_runs_of_non_ascii(self):
        assert delimited.Payload.plausible("ção")
        assert delimited.Payload.plausible("abc")
        assert delimited.Payload.plausible("éé a éée")
        assert not delimited.Payload.plausible("éééé")
        assert not delimited.Payload.plausible("ж")
        assert delimited.Payload.plausible("ÿ")
        assert not delimited.Payload.plausible("÷")
        assert delimited.RUN == 3

    def test_records_split_on_the_delimiter(self):
        assert list(
            delimited.Delimited(text='a;"b;c"\n1;2\n', delimiter=";").records()
        ) == [
            ["a", "b;c"],
            ["1", "2"],
        ]

    @pytest.mark.parametrize(
        ("text", "delimiter"),
        [
            ("a,b\n1,2\n", ","),
            ("a;b\n1;2\n", ";"),
            ("a|b\n1|2\n", "|"),
            ("a\tb\n1\t2\n", "\t"),
            ("a\n1\n", ","),
            ("", ","),
        ],
    )
    def test_sniff_finds_the_one_delimiter(self, text, delimiter):
        assert delimited.Delimited.sniff(text).delimiter == delimiter

    def test_sniff_refuses_an_ambiguous_header(self):
        with pytest.raises(errors.InputError, match=r"\[',', ';'\]"):
            delimited.Delimited.sniff("a,b;c\n")

    def test_check_refuses_duplicates_and_ragged_rows(self):
        delimited.Delimited(text="a,b\n1,2\n\n3,4\n", delimiter=",").check()
        delimited.Delimited(text="", delimiter=",").check()
        delimited.Delimited(text=",\n1,2\n", delimiter=",").check()
        with pytest.raises(
            errors.InputError, match=r"duplicate column names: \['a'\]"
        ):
            delimited.Delimited(text="a,a,b\n1,2,3\n", delimiter=",").check()
        with pytest.raises(
            errors.InputError, match="line 3 has 3 fields, the header 2"
        ):
            delimited.Delimited(text="a,b\n1,2\n1,2,3\n", delimiter=",").check()
        with pytest.raises(errors.InputError, match="line 2 has 1 fields"):
            delimited.Delimited(text="a,b\n1\n", delimiter=",").check()

    def test_parse_reads_decimal_commas_with_semicolons(self):
        frame = delimited.Delimited(
            text="a;b\n1,5;x\n2,25;y\n", delimiter=";"
        ).parse()
        assert frame["a"].tolist() == [1.5, 2.25]
        frame = delimited.Delimited(text="a,b\n1.5,x\n", delimiter=",").parse()
        assert frame["a"].tolist() == [1.5]

    def test_parse_keeps_padded_identifiers_as_text(self):
        frame = delimited.Delimited(
            text="id,v\n02134,1\n2,2\n", delimiter=","
        ).parse()
        assert frame["id"].tolist() == ["02134", "2"]
        assert frame["v"].tolist() == [1, 2]
        signed = delimited.Delimited(text="id\n-01\n3\n", delimiter=",").parse()
        assert signed["id"].tolist() == ["-01", "3"]
        zero = delimited.Delimited(text="id\n0\n3\n", delimiter=",").parse()
        assert zero["id"].tolist() == [0, 3]

    def test_parse_keeps_large_integers_exact(self):
        big = 2**53 + 1
        gap = delimited.Delimited(
            text=f"a,b\n{big},1\n,2\n", delimiter=","
        ).parse()
        assert str(gap["a"].dtype) == "Int64"
        assert gap["a"].iloc[0] == big
        assert gap["a"].isna().iloc[1]
        mixed = delimited.Delimited(
            text=f"a,b\n{big},1\n1.5,2\n", delimiter=","
        ).parse()
        assert mixed["a"].tolist() == [big, 1.5]
        assert type(mixed["a"].iloc[0]) is int
        small = delimited.Delimited(
            text="a,b\n1,1\n,2\n", delimiter=","
        ).parse()
        assert str(small["a"].dtype) == "float64"
        exact = delimited.Delimited(
            text=f"a,b\n{2**53},1\n,2\n", delimiter=","
        ).parse()
        assert str(exact["a"].dtype) == "float64"

    def test_parse_refuses_ambiguous_thousands(self):
        with pytest.raises(errors.InputError, match="thousands separator"):
            delimited.Delimited(text="a;b\n1,500;2\n", delimiter=";").parse()
        assert delimited.Delimited(
            text="a;b\n1,500;2\n2,5;3\n", delimiter=";"
        ).parse()["a"].tolist() == [
            1.5,
            2.5,
        ]

    def test_parse_leaves_text_and_booleans_alone(self):
        frame = delimited.Delimited(
            text="a,b\nTrue,x\nFalse,y\n", delimiter=","
        ).parse()
        assert frame["a"].tolist() == [True, False]

    def test_settle_returns_the_exact_form(self):
        column = pandas.Series([1.0, None], name="c")
        raw = pandas.Series(["1", None])
        assert delimited.Delimited.settle(column, raw) is column
        integers = pandas.Series([1, 2], name="c")
        assert (
            delimited.Delimited.settle(integers, pandas.Series(["1", "2"]))
            is integers
        )
        padded = pandas.Series(["007", "1"])
        assert (
            delimited.Delimited.settle(pandas.Series([7, 1]), padded) is padded
        )
        with pytest.raises(errors.InputError, match="column 'c' reads '1,000'"):
            delimited.Delimited.settle(
                column, pandas.Series(["1,000", None]), ","
            )
        huge = pandas.Series([float(2**64), None], name="h")
        with pytest.raises(errors.InputError, match="beyond int64"):
            delimited.Delimited.settle(huge, pandas.Series([str(2**64), None]))
        decimals = delimited.Delimited.settle(
            pandas.Series([float(2**53 + 1), 2.5]),
            pandas.Series([str(2**53 + 1), "2,5"]),
            ",",
        )
        assert decimals.tolist() == [2**53 + 1, 2.5]

    def test_tablelike_detects_in_memory_tables(self):
        assert interchange.Table(data=pandas.DataFrame()).tabular()
        assert interchange.Table(data=pyarrow.table({"a": [1]})).tabular()

        class Collectable:
            def collect(self):
                return pandas.DataFrame({"a": [1]})

        assert interchange.Table(data=Collectable()).tabular()
        assert not interchange.Table(data="data.csv").tabular()
        assert not interchange.Table(data=[1, 2]).tabular()
        assert interchange.ARROW_STREAM == "__arrow_c_stream__"

    def test_to_pandas_converts_each_supported_form(self):
        frame = pandas.DataFrame({"a": [1, 2]})
        copied = interchange.Table(data=frame).frame()
        assert copied.equals(frame)
        assert copied is not frame
        assert (
            interchange.Table(data=pyarrow.table({"a": [1, 2]}))
            .frame()
            .equals(frame)
        )

        class Streamed:
            def __arrow_c_stream__(self, requested_schema=None):
                return pyarrow.table({"a": [1, 2]}).__arrow_c_stream__(
                    requested_schema
                )

        assert interchange.Table(data=Streamed()).frame().equals(frame)

        class Convertible:
            def to_pandas(self):
                return frame

        assert interchange.Table(data=Convertible()).frame() is frame

        class Lazy:
            def collect(self):
                return pyarrow.table({"a": [1, 2]})

        assert interchange.Table(data=Lazy()).frame().equals(frame)

    def test_to_pandas_refuses_paths_and_other_objects(self, tmp_path):
        with pytest.raises(errors.DataError, match="dataset loader"):
            interchange.Table(data="data.csv").frame()
        with pytest.raises(errors.DataError, match="dataset loader"):
            interchange.Table(data=tmp_path).frame()
        with pytest.raises(
            errors.DataError, match="unsupported table type list"
        ):
            interchange.Table(data=[1]).frame()
