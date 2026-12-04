* **The deserialisation clause's test names the seven sinks the package still has.**
  The supply evidence test expected eight deserialisation call sites; d8b7aae6
  deleted the eighth (`scmle.pipeline.modality_lifecycle.verification.load`)
  with its package, and kinds packages unpickle through `bundle.Bundle.load`,
  a site already counted. A grep of `scmle/` finds exactly the seven
  `joblib.load` sites the static survey finds, so the survey is not blind; the
  test now asserts those seven modules by name, so a sink the survey loses and
  a sink the code drops no longer hide behind the same count.
