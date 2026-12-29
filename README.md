# Scheduling repeated policy evaluations

This repository contains deterministic checks for comparing two policies on a population of instances. On one instance each trial returns a binary result. Given its latent pair of success probabilities, successive trials have independent disturbances. The evaluator pays one per trial, can stop at any time, and may be allowed to revise an initial trial order.

The task is to decide whether the fraction of instances with a conditional improvement of at least 0.60 is high or low. The small example below isolates the value of using feedback to decide *when* to revise an order. The example was selected during analysis. These are mathematical certificates for a constructed family. There are no measured robot, planning or hardware results here.

## Run the checks

Use Python 3.10+ and Node.js 18+ with standard libraries. The current build was checked with Python 3.14 and Node.js 24. Run from the repository root.

```sh
python reproduce.py --quick
python reproduce.py
```

The quick path checks all four small horizons. The full path also checks longer schedules, includes a 54-trial calculation, and may require several minutes and over a gigabyte of free memory. Both work offline. Each run creates its own output directory under `runs/` containing a version and SHA-256 manifest plus the generated JSON evidence. Checks run sequentially. An inconclusive bound for a particular competitor does not invalidate a separately certified sign.

## Scope

- [Model, results and limitations](METHOD.md)
- [Research comparisons](COMPARISONS.md)
- [Assistance and verification record](PROVENANCE.md)

The scripts compare optimum information per expected trial. Savings in the leading asymptotic cost need not hold for a fixed error tolerance. These examples do not establish that a complex implementation is preferable to a short trigger rule.
