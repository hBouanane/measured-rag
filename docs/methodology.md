# Methodology

How results in this repository are produced, and what would make them wrong.

## Known defects in the early results

Results produced before the multi-dataset runner have these problems, in order
of severity.

**Selection on the test set.** Eighteen configurations were scored against the
same 71 questions and the best was reported. With that many configurations, some
win by chance, and the reported margin is optimistic by construction. Those
numbers are upper bounds, not estimates.

**Self-authored labels.** The golden set was generated from our own templates.
Every question names a company, which may favour approaches that use company
metadata — the exact thing being tested.

**No significance testing.** Differences below roughly 0.05 nDCG on 71 questions
are inside noise. Several were reported as comparisons.

**A moving corpus.** Disk failures forced rebuilds at twelve, nine and five
companies. Numbers from different runs are not strictly comparable.

## The standard results must meet

1. **Labels written by someone else.** Public benchmarks with human annotations,
   so question design cannot favour the system under test.
2. **Held-out evaluation.** Configuration chosen on a development split; the test
   split scored once.
3. **Paired confidence intervals.** Bootstrap over per-query differences between
   two systems on identical queries. A claim without an interval is not a claim.
4. **Committed artifacts.** Every run writes JSON carrying the git commit, corpus
   checksum, full configuration and per-query scores, so any number traces back
   to a run that can be regenerated.
5. **One batch.** All configurations against identical data in a single run.

## Reading a result file

Files in `results/` record what produced them. A number quoted anywhere in this
repository should name the file it came from; if it does not, treat it as
provisional.
