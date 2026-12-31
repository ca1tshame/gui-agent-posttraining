# Local research workflows: what improves beyond rules?

**Short answer.** Saving confirmed choices and learning a lightweight ranker helped on some tasks. Updating a 2B visual policy with more 4B demonstrations did **not** reliably improve either held-out paper selection or citation selection. Keep suggestions reversible. A click reaching the intended row is not evidence that the selected paper is relevant.

This is a separate **local** experiment. It is not an OpenApps score, a new public checkpoint or a comparison against a cloud assistant. The research machine ran Windows with an RTX 4070 Laptop GPU (8 GB). The public package is the offline ranking and evaluation subset, not the personal desktop, browser service or a system-wide input controller.

## Run locally

From a source checkout with Python 3.10+:

```bash
python -m eval.local_research
python -m eval.local_research --json
python -m eval.local_filing
python -m pip install -e ".[desk]"
python -m researchdesk --demo
python -m researchdesk.stream examples/research_feedback.json
python -m researchdesk --input my_papers.json
```

The first two commands use only the standard library. The other commands neither call an API nor fetch a model at runtime. The demo is illustrative, not evaluation data. For the last command, provide this format:

```json
{
  "titles": {"a":"Sparse retrieval", "b":"Indexing passages", "c":"Deep vision", "d":"Patch tokens", "e":"Embedding documents"},
  "confirmed": {"Reading": ["a","b"], "Vision": ["c","d"]},
  "queries": ["e"]
}
```

Use stable IDs and at least two folders with two distinct, single-label confirmations each. Ambiguous multi-folder examples are removed. Do not supply answers as queries, filenames or evaluation features. The CLI returns suggestions with prior example IDs, not actions. It refuses repeat IDs or title aliases. When a folder name doesn't resolve the choice, `plain` abstains. Without a supplied `embeddings` map (ID to equal-length numeric array), the demo uses **hashed character features**, not the E5 embeddings used in the study. For sequential evaluation replace `queries` with `sessions` as in [the synthetic format example](../examples/research_feedback.json). Input order within each session is fixed. Current-session corrections enter the next session only. Use `--include-rows` only if you intend to print local IDs and choices.

Modules: [sparse retrieval and fusion](../researchdesk/search_core.py), [folder model](../researchdesk/filing.py), [batch scoring and leakage checks](../researchdesk/improve.py), [pairwise features](../researchdesk/citations.py), [before-feedback evaluation](../researchdesk/stream.py). Inputs must be provided explicitly; the CLI does not scan a home directory, open the browser or move data.

## Separating learning from seeing more information

We track four distinct comparisons:

1. Can a policy on the same held-out screen outperform its earlier weights?
2. Does an earlier reading history help compared with **no** history?
3. Can a learned model beat simple rules using **the same** history?
4. Do later, confirmed corrections improve a system versus freezing its initial state?

These questions have different denominators. A rule tie is defined *before* scoring, not by filtering to errors. A tie of one name-matching rule is not proof no other rule works. Counts in the tables below are successes, not percentages. The different studies and subgroups overlap: **do not add them together**.

### 1. Live paper selection

A real local Datasette instance served records from SQLite. The policy had a visible goal and screenshot of four titles. A choice selected a row, which was clicked after a fresh screen check. The post-action verifier checked the record that actually opened. The target was the designated conference topic, not an expert judgment about a paper's broader relevance. This is constrained navigation, not end-to-end web discovery.

Source: the [ICLR 2024](https://iclr.cc/virtual/2024/papers.html), [2025](https://iclr.cc/virtual/2025/papers.html) and [2026](https://iclr.cc/virtual/2026/papers.html) public schedules. Filtered catalog: 11,425 titles; no abstracts used. The initial two training partitions contained 136 and 120 decisions. The GUI-Owl-1.5-4B teacher supplied 205 verified correct demonstrations. The student visited another 78 decisions. Selective distillation used 25 admitted soft targets plus nine retention examples. A separate 64-item development set kept the previous adapter. No promotion was made from test results. `opd01` is the previous Qwen3-VL-2B adapter, `read01s` is the new supervised update, and `read01o` is its selective distillation successor.

| Arm | 2026 held-out /240 | Keyword abstentions /109 | Inference p50 (ms) | Step p50 (ms) |
|---|---:|---:|---:|---:|
| Keyword rule, abstain on ambiguity | 118 | 0 | — | — |
| Same rule, break ties | 144 | 26 | — | — |
| TF-IDF | 168 | 60 | — | — |
| Base 2B | 144 | 51 | 79.9 | 258.8 |
| Incumbent 2B | 161 | 61 | 80.1 | 262.8 |
| Additional SFT | 158 | 56 | 87.5 | 268.5 |
| Additional SFT + OPD | 160 | 57 | 86.9 | 255.4 |
| GUI-Owl 4B | 182 | 72 | 112.4 | 304.8 |

In the 109-item subset the incumbent fixed 15 base errors and introduced five. The new OPD fixed nine incumbent errors and introduced 13. The lexical rule attempted 131 and made 13 mistakes. TF-IDF was competitive without a visual policy. The five visual arms executed 1,200 held-out decisions. Non-VLM rankers shared 440 distinct row executions, **not** 240 new clicks per method. Timings are measured warm step latencies, not cold starts, continuous frame rates or an entire research job.

A separate 153-item transfer set used 612 additional titles and new goal phrasings. A folder-aware hybrid with 334 historical confirmations reached 104/153 vs 100 for TF-IDF, 88 for the incumbent and 111 for the teacher. On the 70 keyword ties it reached 33 vs 38 for TF-IDF. The hybrid gets an explicit folder; this is not an equal-input policy gain.

### 2. Search and filing, beyond a short list

* In 36 authored bilingual known-item searches over the whole catalog, plain hybrid retrieval found the target at rank 1 in 17 cases and in the first five in 29. Adding three chosen examples for each of nine interests gave **27 and 33**. Rotating to another shelf gave 16 and 31. The main top-five difference is four fixes, no regressions, nominal paired p=0.125. This small set has no exhaustive relevance labels.
* For 1,086 further papers assigned to 29 topic folders, 12 earlier papers per folder were available. On 727 folder-name ties the combined model selected 195 correct first choices and 354 within its top three; a centroid alone got **203** first choices. TF-IDF got 159, sparse history matching 151. Adding more examples was not monotonic (one/two/four/eight/twelve per folder: 92/120/148/202/195). **Do not auto-move files** at this accuracy.
* The feature space in the experiments used [multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small). The combined model uses centered prototype, neighbor and passive-aggressive scores at 0.45/0.30/0.25. The competing term model is regularized logistic regression on word unigrams/bigrams and character n-grams. It is a **learned baseline**, not a pure rule.

### 3. Chronological feedback

A different set of 1,303 ICLR posters covered 14 topic folders and six sessions. The two first-day sessions (415 labels) seed both arms. Predict **all** papers in a later session before giving either model its labels; repeat for four sessions (888 predictions). The static model never receives additional labels. These are schedule-based **proxy** preferences, not a person's clicks.

| Method | Initial only /888 | Updated /888 | Initial only /570 name ties | Updated /570 | Fixed / hurt on ties |
|---|---:|---:|---:|---:|---:|
| Combined ranker (primary) | 492 | 511 | 274 | 287 | 39 / 26 |
| TF-IDF classifier (secondary) | 484 | 511 | 271 | 294 | 40 / 17 |

On the 570 ambiguous cases this is **+2.28 pp** for the primary model (nominal p=0.136), **+4.04 pp** for TF-IDF (nominal p=0.0032). Updating only on mistakes gave 283 for the combined model. Rotating the feedback labels gave 161. The neighbor method alone also reached 294. The evidence supports testing simple feedback memory before another large weight update; it does not establish universal improvement.

#### When two retrieval methods disagree

The classifier and a simple embedding-neighbor rule each picked 294 correct folders on the original 570 ties. Each alone got **63** items right that the other missed. Looking back, when folder names were inconclusive **and** sparse history matching disagreed with the embedding neighbors, the classifier got 98/274 vs 91/274 for the neighbors. This exploratory comparison motivated a separate test. Disagreement is defined from predictions alone; it does not require knowing which suggestion is wrong.

Before scoring, lock the same condition and compare the updated text classifier with (a) a two-example-per-folder version and (b) neighbors given exactly the same historical decisions. Also freeze a third comparator with **all** initial labels to avoid overstating the effect of updates. Two isolated ICLR 2024/2025 workspaces used 107/145 warm-up papers and 259/283 subsequent choices. The first two scheduled poster time slots defined each starting set (13/14 folders with at least two seeds). Unlike the earlier batch study, apply one confirmation at a time, in official time-slot order and stable hashed ID order within slots. That order is constructed, not an attendee's reading log.

| Subset | n | Two per shelf | Full warm-up | Updated classifier | Same-history neighbors | Same-history sparse |
|---|---:|---:|---:|---:|---:|---:|
| All new judgments | 542 | 127 | 321 | 331 | 362 | 310 |
| Folder-name ties | 356 | 74 | 200 | 205 | 226 | 187 |
| Ties + retrieval disagreement, 2024 | 62 | 13 | 23 | 21 | 27 | 14 |
| Ties + retrieval disagreement, 2025 | 66 | 18 | 21 | 25 | 36 | 10 |
| Combined disagreement | 128 | 31 | 44 | 46 | 63 | 24 |
| Also disagree with the centroid (three distinct picks) | 61 | 11 | 20 | 19 | 20 | 17 |

Compared with all warm-up labels on the 128 disagreements, the classifier fixed ten choices and broke eight (+1.56 pp, nominal p=.815). Compared with neighbors, it fixed 23 and broke 40 (−13.28 pp, nominal p=.043). A topic-cluster resampling interval for the latter spanned −42.16 to +14.29 pp across only eleven represented topics. Both years favored neighbors here, **not** proof of universal superiority. On three-way disagreement even neighbors matched only 20 of 61. Keep the choice with the reader.

Exclusions cover previous visual choices, filing and search examples, earlier chronological sessions, and annual-profile tasks plus their fitting pool. We also excluded short or overlapping titles (canonical equality or token-set Jaccard ≥0.75), ambiguous topic metadata and unsupported shelf names. The remaining records still come from the same retrieval catalog. No author-disjoint or unseen-corpus claim. All 542 forecasts were recorded before revealing that item, and the SQLite reports were checked after reopening at ten slot boundaries.

Run `python -m eval.local_filing` to verify the anonymous numeric outcomes, source hash of the exported rows, slot counts, and paired tests. It cannot independently recreate the private runtime timings or verify original poster identities. `researchdesk.stream` now includes both disagreement groups for your own inputs (one session per item to model sequential updates). By default its local demo uses character hashing, not the measured E5 vectors.

### 4. Citation choice: matched controls, negative results included

Research-only evaluation on the [LaMP-1](https://lamp-benchmark.github.io/download) time-based development data ([paper, Appendix F](https://aclanthology.org/2024.acl-long.399.pdf#page=20)). We do **not** distribute benchmark content, labels, IDs, fitted weights, screenshots, derivatives of individual prompts or author histories. Consult the original terms for allowed uses; repository licensing does not relicense the data. Only aggregate counts and paired discordances are released.

Of 1,500 development decisions, 739 had at least ten earlier works, no exact candidate echo and a tie on query term overlap. Only earlier dates were permitted; title aliases and high-overlap title echoes were removed. Without history, the six-feature fit reached 376/739. With the correct history the 17-feature fit reached **465**; a different author's history gave 376. Both models used pairwise differences, the same training rows and logistic fitting. Seven same-history rules included overlap, Jaccard, nearest neighbors, two BM25 variants and cosine. The strongest got **432**. Against it, the learned model fixed 123 but broke 90. The rule comparison was added after the main analysis.

The initial fit excluded known time-split authors and shared query/candidate titles, but 272 of the 739 items shared **earlier** titles with training inputs. For a stricter sensitivity analysis, remove **every** training row with any canonical title, including histories, in either development input collection. Training fell from 3,615 to 1,864 rows. The result was **461 vs 432** (121 fixes, 92 regressions; +3.92 pp; nominal p=0.055), against a no-history refit of 376. On just the 66 seven-rule ties, it achieved 46, vs always choosing the first or second at 32 and 34. This is a post hoc check, not a new test set.

A separate **screen protocol** displayed two candidates and two earlier works on 560 items. Six visual arms made 3,360 verified clicks: base 293, incumbent 283, further SFT 281, OPD 278, 4B 251, OPD without context 271. Pixels used in matched trials agreed; dynamic server timing text outside the inputs was not treated as a content mismatch. In another **1,120 real executions**, OCR plus the paired ranker went from 283 to **322** using two earlier titles (+135/−96, +6.96 pp, nominal p=0.012). The strongest same-screen history rules reached 284. On 328 cases where all seven rules tied, 169→181 (+70/−58, p=0.331); fixed first/second were 152/176. Reaching a row and selecting the right reference were independently checked. Neither this binary task nor its history control demonstrates that a reference supports a manuscript claim.

### 5. Prioritizing a review queue

See [retrospective screening across 69 review pools](local_screening.md) for the offline CLI, common-history controls and a separate sign-flip analysis. Extra context helped; a fitted score was not consistently better than strong rules on the residual tasks.

## What can be reproduced

[Numeric bundle](../results/local_research/manifest.json) · [verifier](../eval/local_research.py) · [regression tests](../tests/test_local_research.py)

* ICLR: one anonymous row per task, category index, selected indices or ranks, subgroup flag and chronological session where applicable. Row numbers are local to each file. `lexical=0` means abstention in the four-choice screens. For filing, `tied` denotes no unique positive folder-name match; the stored forced choice is **not** a positive identification. Sequential labels are zero-based. Other choices are one-based.
* Citation: totals only. The verifier checks the consistency of wins, losses and marginal counts; it cannot reconstruct private row assignments or establish their provenance. The latency file has summary quantiles, not raw clocks.
* In sections 1–4, paired hit-count p-values are two-sided exact binomial tests of discordant pairs. Repeated topics, shared history, exploratory comparisons and unadjusted multiplicity limit inference. The data permit arithmetic verification, **not** reproduction of training or an independent GPU benchmark.
* The local app separately supports explicit searches, exports, log summaries and drafts. No private files, credentials, study sessions, conversations, applications, personal histories, GUI recordings, local paths or trained adapters are included in this release.
