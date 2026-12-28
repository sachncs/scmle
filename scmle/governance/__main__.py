"""Starts the test-set vault: `python -m scmle.governance ADDRESS`."""

from scmle.assurance.custody import vault

vault.Worker.attach().serve()
