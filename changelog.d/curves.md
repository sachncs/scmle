**Learning curves and boosting holdouts survive many uneven classes**

The learning curve now scores each point against the fold's full class set.
A classifier's probability columns are padded to that set, a class it never
saw gets probability zero, and probability scorers such as log loss get the
set as `labels=`. Before this, a short slice that missed classes crashed
with a shape mismatch on tables with many uneven classes (OpenML 41169:
"94 vs 78"). A point whose score is undefined is skipped, for example a
one-vs-rest AUC for a class the held-out rows lack. If too few points are
left, the curve is reported as absent. Only a fit that missed some classes
is padded, and only when its scorer reads probabilities. Label scorers and
decision-score metrics, such as a user metric registered with
`response_method="decision_function"`, still read the model directly. A
decision-score point whose fit missed classes is skipped, because decision
scores have no neutral value for a class the model never saw.

The boosting early-stopping holdout is now stratified per class. Each class
gives `fraction` of its rows, rounded to the nearest row, and always keeps
at least one row in training. Before this, a table with more classes than
held-out rows crashed in scikit-learn's stratified split, and a large
fraction could take every row of a small class. Breaking: the
`MIN_CLASS_COUNT_TO_STRATIFY` constant is removed. A `fraction` outside
(0, 1) now raises `InputError`. The rows chosen for the holdout differ from
earlier releases for the same seed.
