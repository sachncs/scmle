"""Golden tests: the decision trail (build, seal, verify, render)."""

import json
import pathlib
import shutil

from scmle.trail import builder
from scmle.trail import chain
from scmle.trail import show
from scmle.trail import trace

SAMPLE = pathlib.Path(__file__).parents[2] / "fixtures" / "trail_sample"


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
        result = chain.Chain(folder, keys).verify()
        nokeys = chain.Chain(folder, {}).verify()
        golden.check(
            {
                "verification": result.encode(),
                "ok": result.ok,
                "kinds": result.kinds(),
                "nokeys": nokeys.encode(),
                "absent": chain.Chain(tmp_path / "none", keys)
                .verify()
                .encode(),
            }
        )

    def test_render(self, golden, tmp_path):
        folder = Sample.copy(tmp_path / "trail")
        golden.check(
            {
                "text": show.Page.read(folder).render().splitlines(),
                "missing": golden.attempt(show.Page.read, tmp_path),
                "clip": show.Page(document={}).clip("x" * 500),
            }
        )

    def test_tamper(self, golden, tmp_path):
        keys = Sample.keys()
        outcomes = {}
        broken = Sample.copy(tmp_path / "broken")
        (broken / "trail.json").write_text("{not json")
        outcomes["badjson"] = chain.Chain(broken, keys).verify().encode()
        edited = Sample.copy(tmp_path / "edited")
        target = edited / "retained" / "registry" / "registry.json"
        document = json.loads(target.read_text())
        document["tampered"] = True
        target.write_text(json.dumps(document))
        outcomes["edited"] = chain.Chain(edited, keys).verify().encode()
        removed = Sample.copy(tmp_path / "removed")
        (removed / "retained" / "framing" / "framing_draft.json").unlink()
        outcomes["removed"] = chain.Chain(removed, keys).verify().encode()
        wrongkey = Sample.copy(tmp_path / "wrongkey")
        outcomes["wrongkey"] = (
            chain.Chain(wrongkey, {**keys, "analyst": "another-key"})
            .verify()
            .encode()
        )
        for name in outcomes:
            golden.place(tmp_path / name, f"<{name}>")
        golden.check(outcomes)

    def test_seal(self, golden, tmp_path):
        folder = Sample.copy(tmp_path / "trail")
        original = json.loads((folder / "trail.json").read_text())
        resealed = chain.Chain(folder, Sample.keys()).seal()
        document = json.loads((folder / "trail.json").read_text())
        golden.place(folder, "<trail>")
        golden.check(
            {
                "verification": resealed.encode(),
                "same": document == original,
                "head": document["head"],
                "inventory": chain.Chain(folder, {}).inventory(),
                "unsigned": chain.Chain(Sample.copy(tmp_path / "unsigned"), {})
                .seal()
                .encode()["findings"],
            }
        )

    def test_build(self, golden, tmp_path):
        retained = SAMPLE / "trail" / "retained"
        output = tmp_path / "built"
        result = builder.Builder(
            run=retained / "run",
            framing=retained / "framing",
            registry=retained / "registry",
            deployment=retained / "deployment",
            inputs=SAMPLE / "trail" / "inputs.json",
        ).build(output, Sample.keys())
        golden.place(output, "<built>")
        files = sorted(
            str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()
        )
        golden.check(
            {
                "verification": result.encode(),
                "files": files,
                "trail": json.loads((output / "trail.json").read_text())[
                    "head"
                ],
            }
        )

    def test_finding(self, golden):
        finding = trace.Finding(
            kind=trace.MISSING_LINK, step="where", detail="what"
        )
        golden.check(
            {
                "finding": finding.encode(),
                "kinds": sorted(
                    value
                    for name, value in vars(trace).items()
                    if name.isupper() and isinstance(value, str)
                ),
                "link": chain.Chain.link(
                    ({"kind": "a", "title": "A", "facts": {}, "records": {}},)
                ),
                "sign": chain.Chain(SAMPLE, {"analyst": "key"}).sign(
                    "key", "head", {"a": "1"}
                ),
            }
        )


class TestOrigin:
    """`python -m scmle.trail trace` on a bundle."""

    def test_trace(self, golden, tmp_path, capsys):
        import scmle.trail.__main__

        code = scmle.trail.__main__.Command.main(
            ["trace", str(tmp_path / "nobundle")]
        )
        captured = capsys.readouterr()
        golden.check(
            {"code": code, "stderr": captured.err, "stdout": captured.out}
        )
