# Design freeze tools

The authoritative decision and physical handoff are `../FINAL_DESIGN_FREEZE.md`
and `../PHYSICAL_IMPLEMENTATION_HANDOFF.md` relative to the repository root.
`../FINAL_DESIGN_FREEZE.json` records paths relative to the repository root,
including parent-relative report paths, SHA-256 hashes and Git availability.

`verify.py` loads selected frozen models and runs artificial tensor checks only.
It never trains, replays a recording, accesses datasets or communicates with hardware.
It refuses an existing output file. Example from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 .conda/bin/python design_freeze/verify.py \
  --manifest ../FINAL_DESIGN_FREEZE.json \
  --output output/final_design_freeze/new_load_check.json
```

`capture.py` creates a new manifest from authored source/configuration, selected
artifacts and existing load checks. It does not replace an existing manifest.
Its source inventory deliberately excludes dependency trees, bulk caches and
experience shards, raw data, and held-out outcome directories. Preserve old
manifests if an explicitly authorized integration change creates a new freeze.
