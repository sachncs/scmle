* **Breaking: the `fairness` section is rebuilt on AIF360 and a new `assurance` section is on by default.**
  The `Parity` section is now `tasks.Fairness`: `sensitive` (moved from
  `data.sensitive`), `privileged` (a privileged group per column; a column
  left out takes its majority group), `mitigation` (an AIF360 mitigation by
  class name, or None) and the gate variables `parity` (0.10),
  `opportunity` (0.10), `impact` (0.80, the four-fifths rule) and `power`
  (0.80). The new `tasks.Assurance` section holds the opt-in groups of the
  holistic suite with their time budgets (`extended`: `evasion`,
  `poisoning`, `privacy`, `fairness`, `explanations`, `shift`, `labels`,
  `comparison`), the release gate variables (`gates`: `floor`, `margin`,
  `alpha`, `ece`, `cover`, `slack`, `fragile`, `leak`, `pii`, `beta`), the
  gate opt-outs with their reasons (`optout`) and the default suite's share
  of the run budget (`budget`, 0.20). Unknown keys and gate names are
  refused. The replaced keys (`data.sensitive`, `fairness.column`,
  `criterion`, `trigger`, `reduction`, `cost`) and mitigation names
  (`none`, `reweighing`, `group_thresholds`) are now refused, naming the
  key or value that replaced them, and a configuration of version 1 is
  refused rather than migrated. `Project(sensitive=...)` is replaced by
  `Project(fairness=tasks.Fairness(sensitive=...))`; the CLI gains
  `--privileged`, `--extended` and `--optout`, and `--mitigation` takes an
  AIF360 name. `fairness` and `assurance` are accepted in `--config` files
  and job specifications. See docs/RENAMES.md.
