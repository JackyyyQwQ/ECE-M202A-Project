# Handoff verification — December 5, 2026

Verification ran from the separate prepared `main` worktree, after restoring the
external deployment bundle into otherwise absent ignored paths. It reused the
original Python 3.11 environment by absolute path; no environment installation,
model training, firmware build, board execution or evaluation-audio access occurred.

| Check | Result |
|---|---|
| Frozen deployment/report/source identities and both protocol seals | 272 file/seal checks passed |
| V1 and three V1.3 networks | Exact frozen hashes; deterministic repeated scores/actions |
| V5/V6 and all frozen comparator policy loaders | Passed |
| Pinned installed distribution versions | All 83 match the installable handoff lock |
| `pip check` | No broken requirements |
| Receiver/frozen integration/dependency-provenance tests | 37 passed |
| Existing project tests | 14 passed |
| Native C PCM ring, strict clang warnings | Passed: wraparound, availability, expiration, completion |
| Real frozen audio models with simulated packet delivery | 32 complete short/long fixture-policy runs passed |
| Exact controller score/action parity in those runs | 1,000 decision states passed |
| Archive integrity | Every member rehashed against original source; archive SHA-256 recorded |
| Original reports, sources, models and old output | Original workspace retained; no frozen file rewritten |
| GitHub fetch | Failed DNS resolution; latest teammate changes remain unverified |

Evidence is in [verification/summary.json](verification/summary.json),
[receiver log](verification/receiver-tests.log),
[project log](verification/project-tests.log),
[frozen loader log](verification/frozen-check.log),
[fixture summary](verification/fixture-summary.json), and
[pip check](verification/pip-check.log).

The smoke uses development fixture headers, actual TFLite/CNN/BiGRU/controller
execution and simulated packet arrivals. It is not a new physical timing or accuracy
benchmark. TensorFlow emits its existing interpreter-deprecation warning; no
re-export or migration was performed. The existing tests cover legality, arrival
scheduling, retrieval failures/accounting, immutable reporting and frozen parity.

The new packaging helpers only restore/copy verified files and inspect identities.
Report restoration was exercised in a clean parent directory and repeated without
overwriting existing files. Installed upstream source is a clean Git checkout at
the pinned revision. The large historical preservation manifest still describes
the original full research workspace; its omitted outputs and modification times
cannot be validated from the intentionally slim distribution.

Network setup, cross-platform package installation, remote branch freshness,
public evaluation and any additional physical sessions are not claimed as verified.
The project's existing physical results remain the sixteen previously audited
attempts, with the unsuccessful attempt retained.
