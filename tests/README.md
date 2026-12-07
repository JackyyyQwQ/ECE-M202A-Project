# Verification

Run `python scripts/project.py check` for the host tests. The full
`python scripts/project.py test` suite also uses the original firmware fixtures
and build metadata.
The launcher executes 39 receiver/provenance/frozen-evaluation adapter tests, 14
original project tests, five packaging safety tests and the native C PCM ring test.
The suites use synthetic state/packet fixtures and existing development headers,
not internal-test or public evaluation recordings.

`python scripts/project.py verify` checks all original sealed inputs, model hashes,
deterministic masked actions and audio-model loading. `python scripts/project.py smoke`
executes 32 real-model development fixture cases with simulated packet arrivals.
No new physical measurements or accuracy evaluation are implied.

The sole adaptation to an existing test is in `streaming/test_provenance.py`: its
synthetic installed-project entry now uses Git's actual checkout root instead of
mistaking the generated runtime folder for a checkout. The production exporter,
all inference code, all 90 sealed inputs and original test assertions remain unchanged.
