* **The link audit's loopback probes edit the guarantee's current line again.**
  The two frozen probes for
  `test_no_unauthenticated_server_can_listen_beyond_loopback` replaced
  `if gateway is None and not is_loopback(host):` in
  `scmle/security/access.py`, a line renamed to
  `if gateway is None and not local(host):`, so the frozen sample no longer
  applied. Both probes now remove that check; the audit's own runner shows
  the test passes unedited and fails under the edit for both links.
