# Learning useful research workflows locally

**What shipped here:** the portable decision logic and small, anonymised outcome ledgers from a local Windows laptop experiment. This is not a general-purpose desktop-control release. The screenshots, local database, learned weights, machine-specific drivers and personal files are not in this tree. No user's browsing or filing history was needed for these trials.

## Run the checks

From the repository root with Python 3.10+:

```sh
python -m eval.local_routing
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
| 120 profiles × four candidate positions | 169/480 to 179/480 as earlier context grew; dense retrieval alone 175/480 | Small, uncertain increment; not 480 independent people. |
| Abstract cues, 160 later selections | 141 large, 132 routed, 118 incumbent, 124 new SFT, 122 after KL | Retain the larger route for this workload. Distillation can hurt. |
| New filing profiles, 59 choices | 46 routed, 46 incumbent, 41 large; updated fast route 47 | A later candidate failed its promotion check; the 47 is counterfactual, not the live default. |
| Local Python documentation | 21/32 right for both routed and large; six unsupported requests vetoed by both | The routed system still opened eight wrong pages. |
| Unrestricted catalogue recall | target in the shortlist on only 25/96; best measured selector opened 20/96 | Candidate recall, not just model size, is a bottleneck. Unique verbatim excerpts are an entirely different task. |
| 21 new requests, matching followed immediately by application work | early 8, later 12, fixed large with memory 12, nearest baseline 17 complete | Later context helped on four requests, but six abstentions and three wrong outputs remained. Do not enable unattended writes. |

The last comparison involved **105 independent executions of 21 paired requests**, not 105 independent tasks. File output in these experiments was intentionally confirmed in a sandbox even on a wrong recommendation to measure harm. Completion required both the correct source and correct artifact set. The closest-history baseline also wrote four wrong outputs. Higher accuracy alone is not a safety argument. Times include the specified work only; GPU choice latency is not file-delivery latency. No claim of speedup over a cloud agent or of person-specific learning follows from this experiment.

## Practical next step

Log a blind prediction before a real user chooses a tool combination. Compare growing memory, fixed memory, nearest history and literal parsing on the same future requests; never score an abstention as a success. Do not learn or send anything by default. Promote a skill or model only with independent evidence; keep the simpler route when it wins.
