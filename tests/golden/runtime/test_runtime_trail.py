"""Golden tests: the decision trail (build, seal, verify, render)."""

import json
import pathlib
import shutil

import pytest

from scmle.trail import builder
from scmle.trail import chain
from scmle.trail import show
from scmle.trail import trace

SAMPLE = pathlib.Path(__file__).parents[2] / "fixtures" / "trail_sample"
DATA = pathlib.Path(__file__).parent / "data"


class Sample:
    """Copies of the shipped trail sample."""

    @staticmethod
    def keys():
        return json.loads((SAMPLE / "keys.json").read_text())

    @staticmethod
    def copy(target):
        shutil.copytree(SAMPLE / "trail", target)
        return target


class TestTrail:
    """Verification, sealing and rendering of the shipped sample."""

    def test_verify(self, golden, tmp_path):
        folder = Sample.copy(tmp_path / "trail")
        golden.place(folder, "<trail>")
        keys = Sample.keys()
        result = chain.verify(folder, keys)
        nokeys = chain.verify(folder, {})
        golden.check(
            {
                "verification": result.to_dict(),
                "ok": result.ok,
                "kinds": result.kinds(),
                "nokeys": nokeys.to_dict(),
                "absent": chain.verify(tmp_path / "none", keys).to_dict(),
            }
        )

    def test_render(self, golden, tmp_path):
        folder = Sample.copy(tmp_path / "trail")
        golden.check(
            {
                "text": show.render(folder).splitlines(),
                "missing": golden.attempt(show.render, tmp_path),
                "clip": show.clip("x" * 500),
            }
        )

    def test_tamper(self, golden, tmp_path):
        keys = Sample.keys()
        outcomes = {}
        broken = Sample.copy(tmp_path / "broken")
        (broken / "trail.json").write_text("{not json")
        outcomes["badjson"] = chain.verify(broken, keys).to_dict()
        edited = Sample.copy(tmp_path / "edited")
        target = edited / "retained" / "registry" / "registry.json"
        document = json.loads(target.read_text())
        document["tampered"] = True
        target.write_text(json.dumps(document))
        outcomes["edited"] = chain.verify(edited, keys).to_dict()
        removed = Sample.copy(tmp_path / "removed")
        (removed / "retained" / "framing" / "framing_draft.json").unlink()
        outcomes["removed"] = chain.verify(removed, keys).to_dict()
        wrongkey = Sample.copy(tmp_path / "wrongkey")
        outcomes["wrongkey"] = chain.verify(
            wrongkey, {**keys, "analyst": "another-key"}
        ).to_dict()
        for name in outcomes:
            golden.place(tmp_path / name, f"<{name}>")
        golden.check(outcomes)

    def test_seal(self, golden, tmp_path):
        folder = Sample.copy(tmp_path / "trail")
        original = json.loads((folder / "trail.json").read_text())
        resealed = chain.seal(folder, Sample.keys())
        document = json.loads((folder / "trail.json").read_text())
        golden.place(folder, "<trail>")
        golden.check(
            {
                "verification": resealed.to_dict(),
                "same": document == original,
                "head": document["head"],
                "inventory": chain.inventory(folder),
                "unsigned": chain.seal(
                    Sample.copy(tmp_path / "unsigned"), {}
                ).to_dict()["findings"],
            }
        )

    def test_build(self, golden, tmp_path):
        retained = SAMPLE / "trail" / "retained"
        output = tmp_path / "built"
        result = builder.build(
            output,
            run_dir=retained / "run",
            framing_dir=retained / "framing",
            registry_dir=retained / "registry",
            deployment_dir=retained / "deployment",
            inputs_file=SAMPLE / "trail" / "inputs.json",
            keys=Sample.keys(),
        )
        golden.place(output, "<built>")
        files = sorted(
            str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()
        )
        golden.check(
            {
                "verification": result.to_dict(),
                "files": files,
                "trail": json.loads((output / "trail.json").read_text())[
                    "head"
                ],
            }
        )

    def test_finding(self, golden):
        finding = trace.Finding(trace.MISSING_LINK, "where", "what")
        golden.check(
            {
                "finding": finding.to_dict(),
                "kinds": sorted(
                    value
                    for name, value in vars(trace).items()
                    if name.isupper() and isinstance(value, str)
                ),
                "link": chain.link(
                    ({"kind": "a", "title": "A", "facts": {}, "records": {}},)
                ),
                "sign": chain.sign("head", {"a": "1"}, "key"),
            }
        )


@pytest.mark.skipif(
    not any(DATA.glob("trail.TestOrigin.*")),
    reason="deferred: depends on scmle/artifacts/bundle, modified in tree",
)
class TestOrigin:
    """`python -m scmle.trail trace` on a bundle (deferred)."""

    def test_trace(self, golden, tmp_path, capsys):
        import scmle.trail.__main__

        code = scmle.trail.__main__.main(["trace", str(tmp_path / "nobundle")])
        captured = capsys.readouterr()
        golden.check(
            {"code": code, "stderr": captured.err, "stdout": captured.out}
        )
