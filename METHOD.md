# Model and certificates

Draw component A with probability t and B otherwise. In A use a uniform mixture of the success-probability pairs (0.05,0.95), (0.50,0.05) and (0.95,0.50). In B exchange the coordinates. Keep the pair fixed within an instance. Use independent instances. T samples the first coordinate and R the second. The improvement prevalence at margin 0.60 equals t/3. The directional calculations use P at t=0.9 and Q at t=0.1.

For each stopped outcome history h let p(h), q(h) be the ordered-path likelihoods under P and Q. At trial price c, stopping earns p(h) log(p(h)/q(h)). Continuing earns the sum of the two child scores minus c p(h). At the root at least one trial is required. The surplus is the divergence of stopped histories minus the price times expected trials under P. A positive feasible surplus gives a lower bound on the optimal information rate. A negative surplus in a relaxation gives an upper bound. The component bounds the total available information.

| Check | Expected result |
|---|---|
| check_compat.cjs | At depth four the best preset date is two. One earlier result suffices to choose the date of an optimal timed revision. |
| check_fixedtime.cjs | Optimizing over all preset times, including no revision, gives a rate strictly between 0.12885 and 0.12985. |
| check_branch.cjs | One revision at an observation-dependent time has optimal rate in (0.1319,0.1334). Fully adaptive choice has optimal rate in (0.1343,0.1344). |
| check_pilotclock.cjs | Free choice for two trials followed by choosing an intermediate word and a future date still yields an upper bound below 0.1319. For three and four trials this relaxation is inconclusive. |
| check_deadline.cjs | With the initial word fixed until actual revision, locking the date by trial four gives an upper rate below 0.13194. Locking it by trial five admits a rate above 0.13197. This narrow interval was selected during the mathematical analysis. |
| check_envelope.py | Checks a conditional information bound and sharpness examples for a general truncation inequality. Uses the positive five-trial deadline witness computed in the previous step. |

On the 42- and 54-layer calculations, upper relaxations allow unrestricted continuation after the specified commitment and reveal the hidden component at the terminal depth. Lower witnesses use a fixed alternating tail and force stopping by that depth. An initial word by itself does not implement its witness tree. Integer comparisons determine the signs. Rounded numbers in the output are for inspection.

## Truncation bound

If each truncation at 1 through m of a procedure is admissible for a class with maximum rate r and all conditional future divergences are bounded by B, then the original procedure has rate at most r divided by 1−(1−r/B)^(m+1), with limit B/(m+1) at r=0. Let D be its total divergence and t_n the expected number of trials truncated at n. Only paths continuing past n can add divergence. Thus D ≤ r t_n + B(t_{n+1}−t_n) for n from zero through m. Iterating gives the claim. This requires trial-based observations. It excludes the artificial free terminal revelation used in other upper bounds.

For a deadline k every single-revision procedure cut at k+2 trials can be implemented. A remaining decision after trial k can either revise now or use the opportunity after trial k+1, then retain the original last action if needed. These sufficient truncation bounds can be conservative.

## Additional exact checks

Run the full suite to include all three comparisons below.

- `check_trigger.cjs` checks horizons four through eight. Short rules match optimal timing in these examples while retaining optimized stopping and suffix choices. At eight trials any optimal menu must include dates three through seven. A short trigger does not imply a small menu.
- `check_robust.py` checks two exploratory uncertainty sets at horizon four. At radius 0.001 contingent timing strictly improves the robust rate. At radius 0.005 the best preset and contingent rates coincide. This perturbation also changes marginal signals. The result does not isolate dependence alone or establish a general transition point.
- `check_matched.py` checks a separate nine-type control by exact rational arithmetic. It fixes both marginals, the outcome distribution of one paired trial, and the absolute gain distribution across groups. A directed third-order event still separates the groups.

## Feedback, intervention and uncertainty

- `check_transfer.cjs` freezes the initially constructed timing rules and changes the middle success probability to 0.40 and 0.60. These two target sets are reflections, not independent replicates. Reoptimizing stopping and the replacement suffix does not always rescue a frozen timing rule.
- `check_increment.py` audits the value of delaying a deadline one step at a fixed price. The reference and modified policy can have different surviving histories. Checking only the reference prefix can report zero when reoptimization has positive value. Values refer to net information at a given price, not information rates.
- `check_gridrobust.py` uses the matched nine-cell family from `check_matched.py`. A randomized mirror pair attains the center rate simultaneously for the indicated odd perturbations. At depth four the center-optimal contingent trees have nonzero calibration offsets of opposite signs. This is a statement about a design for one instance, not the necessity of using randomization across multiple instances.
- `check_even.py` uses a common four-by-four base. Two alternative perturbations of total variation 0.024 preserve the complete one-arm marginals, the paired outcome law, absolute gains and the target prevalence. The odd perturbation leaves the best robust four-trial rate unchanged by symmetry. The even perturbation strictly lowers both rates, including when both perturbations are allowed. The additional files import the earlier exact arithmetic routines in the same run directory.

All checks are mathematical constructions. No benchmark performance or broad superiority is inferred.
