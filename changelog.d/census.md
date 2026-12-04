**Scorecard test follows the per-clause guarantees summary**

The scorecard test now stubs `guarantees.summary` with the `clause=` keyword
the C12 row passes. It checks the "not measured:" listing on C3, which still
has a pending clause, because all three C12 clauses are now measured. The
rename-close review tables still list all-caps single-word names that were
kept only until `structure.compound` stopped counting all-caps names, and
those names still need to be dropped from the tables.
