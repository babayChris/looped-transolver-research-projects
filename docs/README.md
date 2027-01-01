# Documentation index

Start with the [paper-style summary](../README.md). The write-ups below hold the full methods, tables and replay commands for each study. Dates are the dates on which a study finished or a document was fixed.

Protocols were written before their data existed. Their designs, thresholds and decision rules are kept as they were. On 1 January 2027, references to internal tooling were removed from them, so the SHA-256 digests recorded at registration match the earlier versions. The commit history was rewritten for the same reason. Saved manifests from December keep the original commit ID, `7c87d21`, which is `cc85af0` here. Their "planned" labels describe the day they were written. Current status is in this table.

## Studies

| Study | Question | Protocol | Results | Status |
|---|---|---|---|---|
| Local pilot | Does sharing one block match four untied blocks? | [Protocol](local-pilot-protocol.md) | [Results](local-pilot-results.md) | Complete, 30 Nov 2026 |
| Darcy32 depth sweep | Do more calls of a shared block lower error? | [Protocol](scaled-experiment-protocol.md) | [Results](scaled-experiment-results.md) | Complete, 1 Dec 2026 |
| Darcy32 width sweep | How small can the shared model get? | [Protocol](parameter-reduction-protocol.md), [amendment](parameter-reduction-amendment.md) | [Results](parameter-reduction-results.md) | Complete, 45 runs |
| Darcy32 latency | Where do the models sit on speed and error? | [Protocol](latency-pareto.md) | [Results](latency-pareto-results.md) | Complete |
| LT0 to LT4 | Do extra loops at test time solve harder Darcy problems? | [Protocol](test-time-looping/protocol.md) | [Results](test-time-looping/results.md) | Complete, 9 Dec 2026 |
| LT5, LT6 | Does the recipe transfer to five benchmarks and AirCraft? | [Protocol](test-time-looping/protocol.md) | None | Not run. Both were conditional on LT2, which failed |
| LT7 and follow-ups | FNO-DEQ step count, attention-only conditioning, Plasticity duplicates | [Design](test-time-looping/followups.md) | [Results](test-time-looping/followup-results.md) | Complete, 25 Dec 2026 |
| Update scaling | How does the hidden-state update shrink with depth? | Exploratory | [Results](test-time-looping/scaling.md) | Complete |
| Training recipes | Do the looping results hold across recipes and PDEs? | [Configuration](../configs/recipe_scaling.json) | [Results](test-time-looping/recipe-scaling.md) | Complete, 45 models |
| Compute allocation | Can early dynamics tell which inputs deserve more loops? | [Protocol](test-time-looping/compute-allocation.md) | [Results](test-time-looping/allocation-results.md), [replay guide](test-time-looping/allocation-replay.md) | Complete, 25 Dec 2026 |
| Block sharing | What does sharing cost in the released Transolver++ code? | [Configuration](../configs/direct_sharing.json) | [Results](test-time-looping/direct-sharing.md) | Complete, 12 models |
| Layer analysis | Which blocks matter, and what do they encode? | Exploratory | [Results](test-time-looping/layer-results.md) | Complete, 26 Dec 2026 |
| Selective sharing | Which blocks should be shared at a fixed budget? | [Configuration](../configs/selective.json) | None | Code written, not run |

Interactive versions, to download and open in a browser: [recipes](test-time-looping/recipe-scaling.html), [allocation](test-time-looping/allocation-results.html), [sharing](test-time-looping/direct-sharing.html), [layers](test-time-looping/layer-results.html).

## Background and planning

- [Literature survey](test-time-looping/literature-survey.md): prior work on looped transformers and iterative neural operators, searched 7 December 2026.
- [Sources and provenance](sources.md): primary papers and the pinned upstream code.
- [Research plan](research-plan.md), [compact pilot](compact-pilot.md) and [compute scope](compute-scope.md): the original November plan and budget. The budgeted 85×85 and rented-GPU stages were not run as planned.
- [Looped-DiT for Darcy](looped-dit-darcy.md): a proposed experiment, not run.
