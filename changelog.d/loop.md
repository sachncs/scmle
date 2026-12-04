**The controller simulation runs under a current loop certificate**

Since C1 an L1 alarm retrains only when `loop_certificates.json` holds current,
passing gates H1 and H2 measured under the loop's own settings. The shipped
store's H1 records no method hash, so the controller worlds, which measure what
the controller does once licensed to retrain, alarmed and escalated
`l1_alarm_investigate` instead. They now run under the `certified` fixture,
which still routes every read through the real `warrant.examine`. A new world,
`tests/simulation/test_loop_stale.py`, checks that a stale store still
raises the alarm and asks a person, and that it trains nothing and spends
nothing from the envelope.
