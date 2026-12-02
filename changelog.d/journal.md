* **Breaking: the custody journal is keyed and anchored, and never forgets an opening or a rejection.**
  With a signing key set, every line of `<runs>/custody/<run>.jsonl` is
  chained by HMAC-SHA256 instead of plain SHA-256, so the chain cannot be
  recomputed without the key. Each append also moves a sealed head (line
  count and last digest) in `<run>.head` beside it, so removing the last
  lines, or recomputing the chain without its head, is refused; a journal
  without its head, or a head without its journal, is refused too. A cut or
  non-JSON line is a `BlockedError` naming the line instead of a raw
  `JSONDecodeError`. `Journal.current` keeps every opening and rejection
  recorded before the latest `started` entry, and `Journal.rejected` no
  longer lifts a rejection on a later approval: a rejected gate needs a
  checkpoint that reviews it on every resume, and a reused run id whose test
  set was opened cannot be resumed. `journal.digest` takes the key. Journals
  written before this change have no head and are refused on resume. Without
  a key, a process that can write both files can still recompute them
  together; only the key makes that detectable.
