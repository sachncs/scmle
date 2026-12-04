* **The calibration surface test names Hansen's J test by its phase 6 name.**
  `test_the_named_product_surfaces_are_all_calibrated` asked for
  `overid.py:hansen_j`, the name before the phase 6 rename to
  `overid.hansen`; the `overid.valid` scenario already judges `hansen`
  (`benchmarks/evidence/calibration/scenarios.py`), so only the test was
  stale. Sequential calibration re-piloted at the planned 1786 trials (not
  written): `sequential.trimmed` covers 0.950 (1696; 0.928 to 0.966 at the
  family level), nominal, no refusals. `sequential.contrast` is still
  liberal at 0.875 (1562; 0.844 to 0.901): 120 default-policy positivity
  refusals (81 in period 1, 39 in period 0; 113 with every true propensity
  inside the support) count against it. With the refusal bound relaxed the
  same panels cover 0.937 (0.925 to 0.948 at 95%), one-sided: 5.5% of
  intervals lie above the truth and 0.7% below, with the root-mean-square
  standard error 1.08 times the estimates' spread and the error correlated
  -0.58 with the standard error. A skewness (Edgeworth) correction from the
  jackknife influence lowers it to 0.924, so it is not adopted.
