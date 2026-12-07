# Final Nano firmware

The final implementation is finite prerecorded PCM replay on the Nano 33 BLE Sense
under Zephyr. Frozen DSP, causal normalization, INT8 compact CNN, five-frame USB
batching and the PCM retrieval protocol are unchanged. The final model header is
`tflm_probe/src/model_ds_w0125_window2_block5.h`; historical alternate exports are
archived locally and in earlier Git history.

The [build and flash guide](../README.md#4-build-and-flash-the-nano) uses a public WAV
to prepare frontend constants. The [historical adaptive run](../docs/reports/PHYSICAL_TEST_RESULTS_FINAL.md)
uses its exact fixture header and firmware.
Use `python scripts/project.py build short|long|adaptive` for a fresh build workspace.
The original build/export scripts are in `scripts/firmware/` and are executed at their
original paths inside the ignored runtime. Do not invoke relocated scripts directly.

Course revision: `83a3ac6ccf585b2b647d3d6c654b616de8c29cb8`; existing base image:
`m202a-zephyr:4.4.2`. Reuse the installed OrbStack environment. No firmware rebuild,
flashing or physical session is claimed for this repository cleanup.

Native PCM ring tests run through `python scripts/project.py test`. Live microphone
capture, indefinite operation, session/budget reset design and counter rollover are
future work. Do not modify frozen firmware/controller behavior to conceal these limits.

The [batch build](batch/README.md) loads a different recording over USB before
each timed session. It was used for the later paired physical pilot.
