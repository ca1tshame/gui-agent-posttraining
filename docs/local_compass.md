# Learning useful research workflows locally

**What shipped here:** the portable decision logic and small, anonymised outcome ledgers from a local Windows laptop experiment. This is not a general-purpose desktop-control release. The screenshots, local database, learned weights, machine-specific drivers and personal files are not in this tree. No user's browsing or filing history was needed for these trials.

## Run the checks

From the repository root with Python 3.10+:

```sh
python -m eval.local_routing
python -m eval.commute
python -m eval.desktop
python -m pytest -q tests/test_compass.py
```

The first command verifies the evidence digests and recomputes paired counts, timing and comparisons from row-level outcomes. It does **not** re-run a GPU, perform visual evaluation or prove a click took place independently of the recorded outcomes. The local run additionally checked each opened record, file or application. Look at the denominators: a correct suggestion, a correct opening, a completed export and a silently wrong export are different events.

## Design

* **Routing.** Spend CPU time first on exact text, local retrieval and a user's past corrections. Request the small model where confidence is insufficient, then escalate on disagreement. A policy for navigating documentation need not be the best policy for identifying an abstract. See [route](../researchdesk/route.py) and [selection](../researchdesk/continual.py). Caps and fallbacks are workload-specific, not calibrated probabilities.
* **Long-term memory.** [Memory](../researchdesk/memory.py) and [skill induction](../researchdesk/skills.py) use explicit, scoped confirmations. Successful file creation is not evidence that the user wanted the result. No learning from cancelled runs. Keep the right to revoke, and distinguish model updates from immediately available retrieval.
* **Skills.** [Current](../researchdesk/current.py) and [semantics](../researchdesk/semantics.py) compose local research outputs, abstaining on conflicts. Embedding inference and GUI actions are external to this portable core. Never run an arbitrary generated command. Never use public proxy profiles as personal defaults.
* **Continual distillation.** The local study fitted narrow, decision-only adapters on a 2B student: selected supervised targets, then on-policy forward KL on the four allowed choices on the student's own visited states, with replay. Labels were independently checked, rather than blindly imitating the 4B. A learned update must beat the incumbent on later data, not just its training loss. This was neither a free-form action policy update nor online reinforcement learning.

## Scope and protocol

Windows, one RTX 4070 Laptop GPU (8 GB). Local Qwen3-VL 2B and GUI-Owl 4B inference; quantized language weights and vision projectors. Learning used BF16 low-rank adapters. The model picked from visible options, with deterministic code performing and checking the click. Separate tasks used browser navigation, LibreOffice Writer/Calc and JupyterLab, plus local RIS files. Real applications operated on disposable research materials: no mail, social posts, job applications or external accounts.

Paper metadata came from [ACL Anthology](https://aclanthology.org/faq/api/) at [this revision](https://github.com/acl-org/acl-anthology/tree/e338cafdb85b80593a280a03b1a7ad5ba6a8764d/data/xml). Transformations included filtering, time splits and grouping. No full papers or abstract texts are included. Additional local retrieval used an existing ICLR catalogue. Opposing filing preferences, publication histories and canonical saved outputs are controlled **proxies**, not measured user satisfaction. An item was not shown its future labels as history. Compare arms on the same requests; do not add repeated variants to inflate sample size.

## What worked, and where it broke

| Experiment | Executed result | Interpretation |
|---|---|---|
| Four visible titles, 130 held-out decisions | incumbent 87, two-cycle adapter 92, history-only 96, 4B 100, incumbent plus history and escalation 102 | Routing helped over the incumbent. Updating weights alone did not establish superiority (13 wins, 8 losses). |
| Faster follow-up on the **same** 130 | 104 correct; 65 small and 41 large calls; warm click median 413 ms vs 507 ms for 4B | Exploratory tuning, not independent replication. Tail latency was worse. |
| 120 screens × four earlier-publication profiles | 169/480 to 179/480 as earlier context grew; dense retrieval alone 175/480 | Small, uncertain increment; not 480 independent people. |
| Abstract cues, 160 later selections | 141 large, 132 routed, 118 incumbent, 124 new SFT, 122 after KL | Retain the larger route for this workload. Distillation can hurt. |
| New filing profiles, 59 choices | 46 routed, 46 incumbent, 41 large; updated fast route 47 | A later candidate failed its promotion check; the 47 is counterfactual, not the live default. |
| Local Python documentation | 21/32 right for both routed and large; six unsupported requests vetoed by both | The routed system still opened eight wrong pages. |
| Unrestricted catalogue recall | target in the shortlist on only 25/96; best measured selector opened 20/96 | Candidate recall, not just model size, is a bottleneck. Unique verbatim excerpts are an entirely different task. |
| 21 new requests, matching followed immediately by application work | early 8, later 12, fixed large with memory 12, nearest baseline 17 complete | Later context helped on four requests, but six abstentions and three wrong outputs remained. Do not enable unattended writes. |

The last comparison involved **105 independent executions of 21 paired requests**, not 105 independent tasks. File output in these experiments was intentionally confirmed in a sandbox even on a wrong recommendation to measure harm. Completion required both the correct source and correct artifact set. The closest-history baseline also wrote four wrong outputs. Higher accuracy alone is not a safety argument. Times include the specified work only; GPU choice latency is not file-delivery latency. No claim of speedup over a cloud agent or of person-specific learning follows from this experiment.

## Fresh cross-app requests

Run `python -m eval.commute` to recompute from the four checked files in [results/commute](../results/commute/). These are anonymized numeric outcomes, not a bundled desktop or access to the user's home directory.

**Protocol.** Across 16 additional publication series, 48 new requests each had four disjoint paper candidates. Two private-by-construction *test* profiles assigned opposite output habits to the same two contexts. The assignment cycles through the four combinations and the 240 runs were shuffled. We used earlier public titles as a proxy for prior filing and previously confirmed demonstration traces, not the evaluation labels. No account was updated with outcomes from this evaluation. Each arm clicked through a fresh browser UI. When a plan was offered, a harness authorized the proposed outputs **regardless of correctness** in isolated test directories. This exposes the cost of a bad decision. It is neither user approval nor evidence of safe autonomous delivery. Artifacts were read back; files written for the wrong source or in the wrong sequence count as failures. The real workbench requires confirmation.

| Method | Right paper | Right plan | Verified delivery | Wrong saved | No write | Written P50 / P95 (s) |
|:--|--:|--:|--:|--:|--:|--:|
| Early history, preview | 36 | 32 | 23 | 11 | 14 | 18.12 / 22.47 |
| Expanded history, consensus only | 38 | 34 | 26 | 8 | 14 | 14.61 / 27.35 |
| Expanded history, preview | 38 | 46 | **37** | 9 | 2 | 18.19 / 26.18 |
| CPU classifier + nearest trace | 36 | **48** | 36 | 12 | 0 | **8.45 / 10.02** |
| Fixed 4B selection + expanded preview | 37 | 46 | 36 | 10 | 2 | 10.32 / 23.50 |

- Early → expanded, same preview policy: 64 → 247 historical titles and 4 → 12 demonstrations per profile. **14 gains and no losses**, +29.17 percentage points (series bootstrap 95% interval +19.57 to +38.78). Both sources of memory changed together. The student weights did not change. This is not a weight-training effect and these are not real people's personal histories.
- With the same expanded history, offering weaker plans **for review only** instead of requiring agreement gave +11 completions but also one more wrong write under blind approval. In the expanded-preview arm the nine errors were all wrong paper choices; all 46 offered workflows matched. A well-formed file is not proof of relevance.
- Against CPU: 6 wins and 5 losses, +2.08 points (−10.42 to +14.58). Against 4B: 2 wins and 1 loss. Neither establishes superiority. Across all arms: 208 physical saves, 32 deferrals, no tool exceptions. **48 paired requests, not 240 independent samples.** Timing includes actual model loads within the request and app/file work but not human review. These are conditional save times on different subsets. On the 46 paired writes, preview cost a median 9.30 s more than CPU.
- The full router invoked the student on 29/48 requests and the teacher on 14/48. Its 24 cold requests and deliberate unloading under memory pressure mattered: warm completed-or-wrong writes had median 9.24 s. The standalone startup check below is not a revised estimate for this table.

### What learning changed

Within each of 24 pairs the *planning* request is identical (same purpose wording and source kind), but two test accounts require opposite tool sequences. The article sets differ, so this is a matched comparison **only for planning**. An account-blind deterministic planner with only this wording and source kind cannot give the right sequence to both members of a pair. With early history and review, 16/24 pairs received both correct plans; with expanded history and review, 23/24 did. **Single nearest trace with history got 24/24.** This shows the importance of context, not that a neural planner is necessary.

Among the 14 previously incomplete requests converted to successful delivery, **10 already had the correct paper but no plan**, two had the wrong workflow and two had the wrong paper. Treating each wording pair as one sampling unit gave a descriptive +14.58 to +45.83 percentage-point bootstrap interval for the change, alongside the series-level interval above. Wording pairs and publication series overlap. Reusing the same two accounts limits transfer to individual users.

### Filing and retrieval are different problems

For 170 unseen records across 10 series, a title-only word/character classifier trained on 30 → 238 earlier titles improved top-1 from 40 → 59 (+33/−14; ten-series bootstrap +1.54 to +21.12 points) and top-3 from 79 → 106. A full-history nearest neighbor got 52 and dense similarity 50. Agreement plus margins still got 25 of 45 proposals wrong; **no automatic folder choice**. Only recommendation logic is shipped in [shelves](../researchdesk/shelves.py). Label histories use public metadata, not actual private folders.

For 120 new verbatim inside-sentence queries against 33,909 abstracts, an inverted index plus exact unique-match verification retained 120/120 with warm lookup P50 **167.20 → 8.14 ms** and P95 **235.36 → 15.62 ms**. Eight ambiguous, missing or too-short controls were not resolved. Index construction, UI, and human work are excluded. This is a CPU optimization for quoted text, not a semantic retrieval or GUI speedup.

### Cold start is a separate measurement

Twelve previously run requests were selected by route, not correctness. We opened the browser anew and really clicked for each method, balancing order. For six memory-only selections, deferring model acquisition eliminated all six model starts, reducing median time to click **11.05 → 2.03 s**. For the other six requiring models it did not help: **11.59 → 11.90 s**. The harness checked the same model-visible crop and outcome, not identical entire browser windows. A separate cancellation interrupted startup with no result, taking about 2.15 s to close resources. This is a route-conditioned systems check, not another success evaluation or a measurement of 48 complete deliveries.

### Desktop replication, after the routing change

`python -m eval.desktop` verifies [48 minimized UI outcomes](../results/commute/desktop.json) and the context analysis above. This was **a second execution of the same 48 requests**, not a second test set. A single Windows desktop session started cold with retention enabled, respecting the memory guard for JupyterLab. The workbench's own Qt controls were exercised, including an explicit similarity lookup, the extra review for provisional plans and real confirmation dialogs. Only isolated researcher-owned copies could receive test confirmations. Each test account used a separate copy of its earlier history and did not learn during evaluation. No production or private files needed.

All 48 visible input crops, title selections and output plans (including deferrals) matched the original expanded-preview arm. The browser was actually opened and checked each time. The 46 real outputs included 46 RIS files, 23 Writer workflows and 23 JupyterLab updates. Nine were wrong-source writes, two were deferred, and 37 were correct. The external verification checked file contents against their original run receipts and the intended output order.

| Requests | n | Selection P50 | Total P50 | Total P95 |
|---|--:|--:|--:|--:|
| All, including two deferrals | 48 | 2.83 s | 11.69 s | 30.45 s |
| With a write | 46 | 2.86 s | 11.91 s | 30.61 s |
| Correct deliveries only | 37 | 2.85 s | 11.62 s | 27.79 s |
| Write, model started during this request | 19 | 15.33 s | 25.29 s | 34.84 s |
| Write, no new model start | 27 | 1.51 s | 9.50 s | 12.44 s |

Timing starts with the Select button and includes the confirmations and application read-back, not choosing the four inputs, typing or human think time. No new load can mean an already-resident model or a memory-only selection. Nineteen requests used no vision inference, 15 queried only the student, 14 queried both. The 779.6 s session used a different execution order from the five-arm comparison (one continuous arm, same relative case order). **Do not divide the two medians to claim a causal speedup.** The long tail remains expensive.

## Confirmed next-step hints

[Controlled workflow study](confirmed_workflows.md) adds a portable, revocable next-step memory and a CPU recomputation. Twenty scripted workflows tested delayed approval and habit changes in real applications using isolated data. The conservative rule did **not** beat the latest example on coverage. These step forecasts are not user task completions or a release of a background recorder.

## Practical next step

Log a blind prediction before a real user chooses a tool combination. Compare growing memory, fixed memory, nearest history and literal parsing on the same future requests; never score an abstention as a success. Do not learn or send anything by default. Promote a skill or model only with independent evidence; keep the simpler route when it wins.
