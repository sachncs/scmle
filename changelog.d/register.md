* **The register of spent confirmation sets outlives one output folder.**
  Breaking: `usage.Register` now records each spent confirmation set in a
  per-user register, `confirmations` under the scmle state directory
  (`$SCMLE_STATE`, else `$XDG_STATE_HOME/scmle`, else
  `~/.local/state/scmle`), or in the folder `$SCMLE_CONFIRMATIONS` names (set
  it per project), and keeps the output folder's `.confirmations` only as a
  mirror. A rerun of the same signed charter on the same data into another
  output folder, or after deleting the output folder's record, is refused
  (`confirm.single_use`). With a signing key every entry carries an
  HMAC-SHA256 signature; an altered, unsigned, unreadable or mis-filed entry,
  an entry removed while its mirror or the register's append-only
  `spent.log` still records it, a mirror that disagrees with its entry, and
  an unwritable register are all refused (the set is treated as spent). A
  signed entry read without a key raises a `Degraded` warning and its owner
  is still honoured. Ownership no longer rests on the run's name alone
  (each output folder's first run of a day is `run_<date>_001`): every entry
  carries a random token, and a run owns the set only when its output
  folder's mirror, and the copy in its run directory when the new
  `directory=` argument is given, hold that same entry. So a same-named run
  in another output folder, after the output folder was deleted, or in a run
  directory recreated under the old name is refused, and a run that stops
  between writing the entry and its copies is refused on resume. Removing the entry, its journal line and every mirror
  together still forgets the use; nothing off the machine anchors the
  register.
