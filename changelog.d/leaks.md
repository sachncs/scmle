* **Rare categories are stored as keyed tokens, never by name.**
  A categorical level seen in fewer than `artifacts.FLOOR` training rows
  (5, the k-anonymity floor) no longer reaches the fitted pipeline, the
  novelty detector or `model/reference.json` by name.
  `scmle.preparation.anonymity.Mask` now leads every categorical encoder and
  replaces such a level by `artifacts.token`, an HMAC-SHA256 under a key
  derived from the fitted levels, so the encoder stores the token and still
  maps the same level the same way at prediction. `reference.Frequencies`
  keeps rare levels under their tokens (key in `salt`) and still counts them
  as seen. `artifacts.Interface` gains `salt` and `admits(column, value)`,
  and `artifacts.conceal` gives the stored form of each level; the schema
  writer must still call it before `model/schema.json` stops naming rare
  levels. Breaking: encoded feature names of rare levels are now tokens
  (`region_~<16 hex>`).
