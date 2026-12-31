# Does learning a work sequence help with the next step?

A deliberately narrow test: can a local memory anticipate a **category** of action before the next application event? It cannot tell which paper to read, what to write, or whether a task succeeded. No desktop permission, screenshot, file name, URL, private session, trained weight, hook or executable macro is in this release.

## Reproduce the comparison

```sh
python -B -m eval.confirmed_workflows
python -B -m pytest -q tests/test_habits.py
```

[Habits](../researchdesk/habits.py) is a portable, in-memory implementation for the reduced alphabet. [The evidence](../results/confirmed_workflows.json) contains only step categories, the approval cutoff, anonymised predictions and three counters from scripted tests. Use one bank per project. Slots here are independent test outputs, not users or timestamps. Confirmation and replacement each require a separate decision. Forgetting rebuilds the active votes. There is no raw-event importer.

## How the observations were made

- Disposable Windows application profiles and test directories, not a user's history. The local rig opened public documentation and research pages in Chromium, selected items in Explorer and saved files via a VS Code test host. For the log study it used disjoint portions of measured timings from four earlier tests, produced numeric summaries and wrote them through VS Code. The driver, not the predictor, chose all actions and expected output contents.
- Local tests compared the prefixes recorded before each next operation to the UI signal stream, checked output bytes and application receipts, and confirmed eligible test candidates **only after the indicated groups**. The predictor has no way to dispatch a suggested action. In blind mode forecasts stayed hidden. Publication omits the platform-specific observer, consent UI, profiles, authentication, logs and original files. The two commands recompute the abstract decisions; they do **not** reproduce the desktop trial.
- The first project had eight routines: public manual → table → open and save note, or paper → citation → open and save manuscript. The last routine switched to a note. The first four were reviewed as one batch, then the remaining four as a second batch. The second project had three sessions of four routines: select a timing log → open and save a summary. Table outputs gave way to notes, followed by a one-off table and a return to notes. Each new session started with the previously confirmed examples, never the pending ones. We did not pool a repeat of the reading trial.
- `after` counts examples approved **before** this trace. A batch's own members cannot teach one another. `forecast[i]` predicts `observed[i+1]` after seeing positions 0 through i. A null is an abstention, not a success. Each trial result is an independent output slot but routines share the same layouts and templates; these are not independent user samples.

## Decision rule and controls

**Stable** takes the longest seen suffix (up to five actions). From the last four related confirmations, it requires at least two supporting outputs, 75% agreement and the last two votes in agreement. Endings and contradictory continuations count against a suggestion. A contradiction on a longer suffix cannot be bypassed by trying a shorter one. **Fixed** holds the same rule at session-start memory. **Latest** takes the most recent continuation for the longest matching suffix. The latter two used identical prefix information and approved examples at the applicable cutoff. No text request was supplied, so there is no literal-instruction baseline.

| Controlled session | Opportunities | Stable | Fixed | Latest |
|---|---:|---:|---:|---:|
| Reading, including cold start | 24 | 11 / 1 / 12 | 0 / 0 / 24 | 11 / 1 / 12 |
| Log summaries: tables | 8 | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 / 8 |
| Switch to notes | 8 | 2 / 1 / 5 | 0 / 4 / 4 | 6 / 1 / 1 |
| One exception, then notes | 8 | 4 / 1 / 3 | 7 / 1 / 0 | 6 / 2 / 0 |

Triples are **correct / wrong / abstained**. The last four reading routines give 11 correct out of 12, exactly tied with latest. Across the 16 post-cold log decisions, stable produced 6 correct, 2 wrong, 8 abstentions. Fixed produced 7, 5, 4 and latest 12, 3, 1. A stricter rule missed useful opportunities. In particular, after a one-off exception, leaving memory fixed did better than updating it. Neither the size of an abstention penalty nor the cost of a wrong hint is known for a real user.

**Interpretation:** this verifies delayed learning and withdrawal, not superiority over retrieval or an improvement in user productivity. A validation with people would need voluntary, prospectively logged decisions and a denominator that includes disregarded or missing opportunities. These studies changed no policy weights.
