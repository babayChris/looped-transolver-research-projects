# Resource amendment to the parameter-reduction study

Recorded 2026-12-01 at 21:12 UTC, before fresh test access and before any
width-8 training. The original protocol and registration remain unchanged.

The original five-width plan specified 45 training trials. The width-64
controls took about eight timed minutes, and width 32 took almost as long:
reducing width barely reduced update time because fixed GPU costs dominated.
The full sweep was re-estimated at 35–40 minutes. The user's existing runtime
preference was “About 15–30 minutes on this Mac.” A preference question was
sent while width 16 continued; no new instruction had arrived at the boundary.

To stay closer to that preference, retain widths **64, 32, 16 and 4** and defer
width **8**. This completes **36 trials**, leaving the nine width-8 trials
**Planned, deferred for resources**. The tested width-4 endpoint still covers
the maximum planned parameter reduction. No width-8 accuracy was observed or
used to make this change. All started training trials at the first three
widths finished; none was discarded or replaced. The original runner stopped
at that completed-width boundary, and the width-4 endpoint ran separately
with its original configuration. Training operators and hyperparameters did
not change. Each width retains its own original source snapshot and hashes.

The 2% relative degradation margin, validation-only candidate selection,
fresh training seeds 20–22, and untouched test indices 200–399 are unchanged.
All completed configurations will be evaluated and reported. The missing
width-8 point is a coverage gap; no accuracy claim will be made for it.

The machine-readable event and exact time are in
`runs/darcy32-parameters/amendment.json`, exported to
`output/darcy32-parameters/amendment.json` on completion. The revised analysis
records its own source checksum; it honors this explicit exclusion while
preserving the original plan and run configurations.
