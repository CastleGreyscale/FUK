"""
LoRA training — DiffSynth-Studio, inside FUK.

Ported from the standalone lora-curator / lora_backends tooling in
~/ai/training, keeping only the DiffSynth path. The decisive difference from
that tooling: training runs FUK's *own* vendored DiffSynth under FUK's own venv,
so the tree a LoRA is trained against is by construction the tree it is
generated with. The commit-parity check the external tooling needed has no job
to do here and is gone.

Modules:
    config           project.toml load / in-place update (same schema as the CLI)
    diffsynth_train  validation, dataset metadata, train command construction
    progress         whole-run ETA + loss rebuilt from DiffSynth's loss.csv
    annotate         control-image generation (run as a subprocess)
    captions         caption n-gram analysis

Import as `core.lora_training` (the server's import shape). Modules here use
relative imports only, so the bare-name / core-name module identity trap
cannot split their state.
"""
