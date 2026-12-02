* **Breaking: a signed envelope or package with no key to check it is refused, trusted or not.**
  `envelope.read` and `envelope.check` used to accept a signed payload
  checkpoint or package manifest when no signing key was set and the caller
  passed `trusted=True`, while `Bundle.load` refused the same case. A
  signature that cannot be checked may be an invalid one, so both now refuse
  it like one, as bundles do; `trusted=True` still vouches for an unsigned
  file (outside production). The shared decision lives in `envelope.admit`.
