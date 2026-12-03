* **C12: the 14 audited links that did not enforce their guarantee now point to tests that do.**
  The first run of the link audit found 14 sampled links whose test still
  passed after the statement was made false. Each probe in
  `benchmarks/evidence/enforcement.toml` now names a test that checks that
  statement. Its doc, quote and edits are unchanged, and a comment names the
  test it replaced. Seven of those tests already existed and only checked
  another clause of the same row: the loopback refusal (threat model and
  tenant isolation), the Holm family of four in c2.md, the test interval of
  a block split (BREADTH.md), the ingest manifest files, the entity group
  column and the vault binding. The other seven are new, in
  `tests/unit/test_link_*.py`: an unsigned bundle is refused unless vouched
  for; the service checks the bundle signature itself; a failed
  verification cannot start again; nearby geospatial features share a block
  and a partition; an attested leakage suspect is recorded at tier
  `attested` in both the table and the ledger; and sensitive image metadata
  holds release until a reviewer disposes of it. That last check needs no
  Pillow. The old EXIF test was skipped without Pillow and so never failed.
  In BREADTH.md the geospatial sentence now starts on its own line, so the
  opt-in refusal test no longer links to it. Rerun without `--write` under
  heavy load: 12 of the 14 enforce. The two integration tests (ingest
  manifest, entity group) timed out at 300 s before they could be judged.
