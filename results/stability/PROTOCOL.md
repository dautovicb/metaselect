# Testing exact first choices on 36 further studies

The primary selector averages macro-F1 over the existing three repeats. When
the top two means differ by more than 0.01, keep that ranking. Otherwise,
compute both expanded repeats for all five classifiers and average all five
repeats equally. Prefer the first classifier in benchmark order whose mean
is within both 0.01 and one paired standard error of the leader. Use the
sample standard deviation of the five paired score differences divided by
the square root of five. This measures sensitivity to the folds. Repeats
reuse observations, so this is a heuristic. Keep the original estimates.

Compare against the default, the mean of three, and the mean of five. As a
low-cost comparison, use benchmark order within 0.01 of the three-repeat
mean leader, without further fits. The earlier 44 studies informed the
design. Exploratory alternatives included fold ranks, wins, accuracy,
prediction disagreement, uncertainty, and learned combinations. Replay the
archived 20 additional studies separately with their distinct partitions.
All previous panels have been examined before.

Use every study in [sources.csv](sources.csv), selected by schema and split
feasibility from Rdatasets, generally larger than the last panel. Exclude
incomplete records for the named columns. One further table, mlmRev
Contraception, had too few independent groups after linking districts and
duplicate profiles. Keep normalized duplicates and specified groups together
in both levels. Use stratified 80/20 splits where profiles are unique and
the first of five grouped folds otherwise, with seeds 41, 83, 137. Verify
distinct partitions, disjoint groups and training target checks. Freeze
all validation scores and choices before assessing the five unchanged
classifiers. The five-repeat comparator requires all 95 fits even when the
primary selector would stop after 45.

A hit requires the best measured macro-F1, including exact ties. Report mean
loss to the winner separately. Stable 70% requires at least 26 of 36 hits
on each seed and a 95% whole-study bootstrap lower endpoint of at least
70%. Use 10,000 draws with seed 81, keeping each study's splits together.
Retain the current default unless the paired lower endpoint for improvement
exceeds zero and no seed loses hits. No adjustments after assessment.
