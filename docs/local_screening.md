# Which papers should I read next?

A small local ranker can change its shortlist after each explicit decision. Two comparisons matter: **does updating help relative to a frozen classifier**, and **does a fitted classifier beat a competent rule using the same history**? They did not have the same answer.

In a new set of 12 reviews, supplying abstracts to the same classifier was more useful than replacing the rule ensemble on its hardest cases. **Do not use a rank to exclude a paper.** These are retrospective screening experiments with historical inclusion decisions, not evidence about any particular person's taste or a validated review procedure.

## Try it offline

From a source checkout (Python 3.10+):

```bash
python -m pip install -e ".[desk]"
python -m researchdesk.screen --demo
python -m researchdesk.screen --input reading.json --limit 5
python -m eval.local_screening
python -m eval.local_screening --json
```

Example `reading.json` (illustrative only):

```json
{
  "criteria": "Interruptible interaction with local desktop agents",
  "titles": {
    "a": "User intervention during a long desktop workflow",
    "b": "Computing equilibrium temperatures in ocean basins",
    "c": "Resuming a document search after an interruption",
    "d": "Assessing latency in interactive agents",
    "e": "Statistical learning for climate data"
  },
  "feedback": {"a": 1, "b": 0}
}
```

Use short stable IDs. Add 1 for a paper you would keep, 0 for a paper you explicitly deprioritize. **Omit unread items** from `feedback`. Review and update the file, then run the same command again. No ID is a feature. Only IDs not yet rated can appear in the returned priority lists. The CLI never visits URLs, writes decisions or changes your library.

* Input: UTF-8 JSON, at most 12 MiB, 3–3,500 distinct titles (6+ canonical characters, at most 520 characters). Limit: 1–100 proposals per method.
* Optional `abstracts` maps IDs to plain text (up to 4,400 characters per item; at least three bodies of 100+ characters). Missing entries are blank. Do not supply inaccessible text, annotations or target labels as abstracts.
* `keywords` uses the criteria. A positive example enables lexical history (mean and max), a nearest vector and a Rocchio-style query update. Explicit examples of both classes enable `linear`, balanced logistic regression. The abstract mode also exposes reciprocal-rank `fusion` of five non-fitted controls and a separate hybrid `adaptive`. Rankings are alternatives, not calibrated probabilities.
* Each run refits from **that review's** explicit history. Vocabulary and IDF use the current unlabeled pool; features are sparse text vectors. This is not a language-model update. A filter, vote, chosen paper and completed GUI action are different events.

## What changed after feedback?

Source: [SYNERGY+](https://github.com/asreview/synergy-dataset/tree/d6c46f32bd0e325a64eafa9da6dd3bdb9db5579f), [dataset license](https://github.com/asreview/synergy-dataset/blob/master/LICENSE). These are selected subsets, **not** official benchmark scores. The 23 test folders named in version 2.3 of `synergy-dataset` were excluded. Public eligibility text provided the query. Only open-access records with a usable title and cleaned abstract were considered, even for title-only trials. Ambiguous title aliases and shared normalized titles were removed; review pools required at least two positives and two negatives. Later sets excluded earlier titles. The abstract cohort also excluded prior source identities. This filters out many difficult and closed-access records. Historical inclusion is an imperfect proxy for what a reader would want.

| Subset | Reviews | Eligible titles | Historical inclusions | Protocol |
|---|---:|---:|---:|---|
| Computing and e-learning | 13 | 6,371 | 184 | Title ranking; also sequential replay |
| Further reviews, including cross-domain tasks | 44 | 22,500 | 1,087 | Title ranking; same-history challenge |
| New sources with abstracts | 12 | 35,306 | 683 | Paired input views; stronger challenge |

**Seeded, 10% reading budget.** Start with one positive and one negative, excluded from scoring. Compare priorities on the rest. Reveal decisions after each batch of up to ten. Average recall over three seed draws, then equally over reviews. A method that updates can select a different history. Frozen models use just the two original examples.

| Set | Criteria only | Frozen classifier | Updating classifier | Frozen positive lexical | Updating lexical |
|---|---:|---:|---:|---:|---:|
| Computing | 28.97% | 35.49% | 42.96% | 37.73% | 45.57% |
| Further reviews | 23.58% | 35.42% | 39.89% | 35.36% | 43.27% |

The classifier gained **4.47 percentage points** in the second set (26 better, 9 worse, 9 tied; nominal p=.025). By contrast, updating simple positive lexical similarity gained **7.91 points**. Reviews sometimes share a source. In a sensitivity check weighting the 29 source groups equally, the classifier gain shrank to **2.62 points** (95% interval −1.58 to +6.56, p=.225). Do not treat all papers as independent trials.

**A practical replay without free examples.** In the first 13 reviews, one-at-a-time feedback in the local service gave 32.80% for the query, 49.06% for updated lexical similarity and 44.95% for the classifier path (637 reads per method; respectively 40, 92 and 84 hits of 184). Macro recall is not the pooled fraction. The title service can fall back to positive lexical feedback until both labels exist. In a separate masked union of proposals with a shared history, the refit and lexical methods each hit on 26/134 rounds, vs 8 for a fit frozen once both classes were available. Masked means the proposing method was withheld until decisions were recorded; decisions here came from historical labels, not a blinded human study.

## What if the usual rules miss it?

Use the same seeds and the same first 5% selected by the title query. Freeze the shared evidence. Each method now has the same next K slots (the difference between the rounded 10% and 5% budgets per review). Evaluate once on the common pool and again **after removing the union of the next K items proposed by each prespecified rule**. Do not reveal the removed items' decisions. Rules: query, positive lexical mean and maximum, nearest TF–IDF and Rocchio. The last set removes those lists **and their fusion**, for both input views. This is a conditional challenge, not a claim that all possible rules fail.

The following percentages are *incremental coverage*: hits in the next K divided by **all original non-seed positives**, averaged over draws and reviews. They are neither precision nor recall conditional on the residual positives.

| Same evidence | K across reviews | Frozen classifier | Updated classifier | Rule fusion | Updated − fusion |
|---|---:|---:|---:|---:|---:|
| 44 reviews, titles, common | 1,123 | 18.50% | 24.10% | 24.70% | −0.60 pp |
| 44 reviews, titles, residual | 1,123 | 6.01% | 6.61% | 9.38% | −2.77 pp |
| 12 new reviews, titles + abstracts, common | 1,761 | 26.20% | 41.01% | 40.40% | +0.61 pp |
| 12 new reviews, titles + abstracts, residual | 1,761 | 4.98% | 6.09% | 7.76% | −1.67 pp |

On the last, prespecified residual comparison the refit won in 4 reviews, lost in 5 and tied in 3 (95% paired interval −6.64 to +1.94 pp, p=.648). **No demonstrated advantage over rule fusion.** The same refit gained only 1.11 points over its frozen counterpart (p=.517). In the 44-review residual set the corresponding gain was 0.60 points (p=.518).

**Secondary cold start on those 12 reviews:** no seeds, query fallback, ten-at-a-time feedback, 3,530 reads per method (10%). Updating from titles found 407 of 683 positives (58.41% macro); adding abstracts found 456 (65.56%, **+7.15 pp**, 10 wins / 1 loss / 1 tie, nominal p=.0088). Full-view rule fusion found 381 (59.85% macro); the fitted model's +5.71 points over fusion were uncertain (p=.195). This compares entire priority paths; their subsequent feedback histories differ.

## Does this transfer to newer publications?

Two further **diagnostics on the same papers**, not new independent corpora. No new human decisions were collected. The local desktop keeps feedback in separate projects. In this offline subset, pass the same JSON format twice:

```bash
python -m researchdesk.screen --input new.json --previous old.json
python -m researchdesk.screen --input new.json --previous old.json --residual
python -m eval.local_transfer
```

Use matching criteria and text mode. For the first command supply at least three new titles, no old judged IDs or title aliases, and at most 3,500 total including inherited decisions. Unjudged old items stay out. The second command requires both classes and 12+ remaining items; it withholds the union of the top 5% (rounded, minimum one) per non-fitted rule and their fusion **on this call only**. Output is a list of suggestions per method, not a hidden vote. No decisions are written.

**Future publications.** After excluding one undated title, split each review on whole publication years nearest 50% and 75%, in order. Take only the first 10% by query keywords in each of the two older tranches (4,825 decisions, 266 positive). Rank 15,907 later titles without using dates or later answers. Within each review compare the top round(10%) of that newer tranche. Use a common feature space. Fixed uses decisions only from the oldest tranche; refit, history retrieval and fusion have both earlier tranches. Fall back to query matching for a missing classifier (15 fixed, 9 refit). This is a publication-date proxy, not the order in which the reviews happened.

| Macro precision | Query | Mean-history BM | Rule fusion | Fixed | Refit |
|---|---:|---:|---:|---:|---:|
| Newer papers | 10.62% | 17.71% | 17.50% | 15.99% | 17.77% |
| Outside six shortlists | 4.20% | 6.64% | 6.11% | 5.60% | 5.42% |

The second row removes the union of the top **10%** lists of five rules plus fusion before taking the same number of new choices. Keep reviews even when no positives remain. Unlike the earlier coverage table, the denominator here is picks per review (1,591 total per arm). The classifier's advantage over fusion was +0.27 pp on all and −0.69 pp on residuals (95% paired interval −1.99 to +0.54, p=.311). On residuals the pooled totals were 75 vs 76; equally weighting 53 source groups yielded −0.29 pp. Relative to fixed it gained +1.79 pp on all but lost 0.18 pp on residuals. Giving the model history is different from proving that fitting helps.

**Interactive residual replay.** In a separate test of the local service, start from a 5% keyword warm-up and use the 5% exclusion above for eight rounds. Use titles in the first two cohorts, titles and abstracts in the third. Two oversized reviews were not run; nine had no warm-up positives. Across 58 remaining reviews we revealed 1,599 additional historical decisions for the union of four methods' top picks after they ranked (2,511 warm-up reads including the nine ineligible reviews). Each method gets one score per round regardless of coincident picks. First-pick positives: fixed 39, updated 43, history retrieval 45 and fusion 49 out of 464. Updated minus fusion: −1.29 pp (95% paired interval −4.74 to +2.37; p=.562). These are conditional picks, **not** evidence that every rule fails, nor an estimate of human screening time saved.

[Transfer evidence](../results/screening/transfer.json) · [Recompute](../eval/local_transfer.py). Anonymous counts only, no project histories. The two checks reuse earlier material and should not be added to the sample size.

## Verification boundary

[Verifier](../eval/local_screening.py) checks the pinned [manifest](../results/screening/manifest.json), counts, denominators and paired contrasts from anonymized review summaries. Sign flips are two-sided, exact up to 16 units and 100,000 Monte Carlo draws otherwise; percentile intervals resample 10,000 times by review. Intervals and p-values are exploratory and unadjusted. Source-group sensitivity above is a separate analysis, not an independent replication.

The package contains the [title](../researchdesk/screening.py) and [abstract](../researchdesk/abstracts.py) ranking functions and the offline CLI. It does not redistribute review inputs, per-item decisions, trajectories, user projects, desktop binaries or weights. Summary checks cannot reconstruct raw selections, verify corpus independence or demonstrate gains for a new user. See also the [other workflow studies](local_research.md).
