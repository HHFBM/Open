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

## Revisions, date menus and calibration

- `check_compile.cjs` computes the minimum number of suffix replacements on the worst outcome path among all unconstrained rate maximizers. The initial word is free. Replacing any remaining suffix costs one revision. Stops require none. This counts changes to the plan, not changes of test between consecutive trials. The verifier uses an independent word enumeration for horizons three through ten and replays a witness at every tested horizon.
- `check_complement.cjs` shows that optimizing a set of allowed dates for a single revision need not have diminishing returns. At five trials and price 0.12, the best surplus improves over the empty menu exactly when the menu contains date 4 and at least one of dates 2 and 3. A seven-trial example retains a positive cross difference with four strictly positive surpluses. Removing early stopping changes the signs in some controls.
- `check_clock.py` gives a separate four-trial example with two classes of distributions. At a common least favorable pair every tree has the same rate. To attain this rate for the full classes with one revision, the revision date must be allowed to remain open through trial two. Trial one is too early even for randomized plans. The reverse direction is easier. This example allows zero latent weights and all reachable observed leaves have positive probability.

### Compiling a rate-optimal tree

At each state retain every optimal action of the unconstrained dynamic program, including ties. Let k be the least worst-path revision count if a fresh suffix is chosen for free. Store the language L of initial suffixes attaining k. With an inherited suffix and fewer than k revisions left no suffix works. At k the suffix must be in L, since an immediate replacement would leave fewer than k revisions. With more than k revisions every suffix works by immediate replacement. An optimal stop gives k = 0 and accepts all suffixes.

Otherwise take the minimum over optimal first actions of the maximum child count. At that budget, test each optimal first action by intersecting its two child languages at the given budget. Both outcomes inherit the same tail. Prefix with the action and take the union. A nonempty language attains the lower bound. If empty, one extra revision suffices since both children of a minimizing action can then replace immediately. Repeat the language computation at this higher budget. This recursion applies to a specified pair of populations and common positive observation support. The size of the reduced decision diagram can grow with the instance.

For the central example at horizons 3 through 10 the counts are 1, 2, 2, 2, 4, 3, 2, 4. At horizon 6, resolving ties in a fixed order before compiling gives 3 in each of the two tested orders. The optimum with all ties retained is 2. No reduction in wall time or feedback monitoring follows from a lower revision count.

### Composite four-trial example

Code Y = 1 for a T failure or an R success. Coordinates below are probabilities of Y = 1. The high class mixes point (0.883,0.883) with weight 1−s and an equal mixture A on (0.62,0.99) and (0.99,0.62) with weight s in [0,0.1]. The low class is the segment between point masses on (0.5,0.5) and (0.4,0.4). At s = 0 against (0.5,0.5), the one-step log likelihood ratio has the same mean r under either action in the high world. For K ones in N trials, the centered terminal log likelihood ratio is a positive constant times K−0.883N. A nonnegative expectation of the latter under A therefore certifies growth throughout the high segment. The likelihood multiplier has mean at most one throughout the low segment.

Try T until the first zero, then R until the next zero, capped at four trials. After two initial ones, fix the possible replacement date at three and choose the last action at that date. The expectation under A is 0.003139139. For a deadline of one it is at most −0.0033868815. The check also directly bounds the largest surplus at price r for s = 0.03 against (0.5,0.5) below −0.000113742 for that earlier deadline. The parameters were selected analytically and by exploration.

## When the required budget changes

- `check_phase.cjs` computes a family of thresholds by exact ratio optimization. Retain the transformed outcomes of the four-trial example. Replace 0.883 by p and (0.62,0.99) by (u,v). Under the equally weighted pair of orientations A, let K count ones and N count trials. For each tree class the largest p preserving the center rate on both composite classes in the forward direction is the largest ratio of expected K to expected N under A. This follows by the positive log-odds factor in the preceding section. A negative slope for all trees excludes every mixture by taking a sufficiently small positive s.
- For (0.62,0.99) and four trials the exact thresholds, in increasing order, are 27397789/31486820 without revisions, 17354771/19815700 with a preset date, 689536439/781669100 with deadline one, and 704605229/797256400 with deadline two or unrestricted choice. The check covers horizons two through eight for four parameter pairs, including equal arms. An independent labeled-tree enumeration verifies the revision-count calculation through four trials for the first pair and through three for the others.
- `check_interior.py` is a distinct four-type example. Write P for the point (0.883,0.883), A for the two orientations above and B for (0.5,0.5). Put e = 0.001. The high center is (1−e)P + e[tA+(1−t)B], the low center is (1−e²)B + e²(A+P)/2. Choose t at a root of the difference in rate between the two trees in the code. The endpoints of the printed rational bracket have opposite signs. Add any multiple in [0,e/4] of A−0.08B−0.92P on the high side and any multiple in [0,e²/4] of B−P on the low side. All four latent types have positive mass throughout.
- Four labeled trees are optimal at these centers. The first can preselect date three. The second must revise after outcome string 10 while retaining a last-letter choice after 11. It therefore needs deadline two. The other two trees exchange the actions in the transformed coordinates. Only the second and its reflection retain the bound among the four deterministic trees individually. A common shift in the high population bounds the rate loss for deadline one strictly above 8.2247e−8. The required revision count stays one. This small strict gap alone gives no evidence of practical savings.

The interior calculation uses rational interval endpoints. For logarithm arguments in (1e−10, 1e10), 60-digit decimal division and correctly rounded logarithms are enclosed with 1e−55 padding on each side. The reported decimal values are for display.
