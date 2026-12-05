# Vendor Dependencies

This directory contains third-party repositories installed during setup.

## Contents

Pinned in `fuk/vendor_manifest.toml` (commit + patches per tree):

- `DiffSynth-Studio/` - Core generation backend (shared pin with DAMMIT)
- `Depth-Anything-3/` - Depth estimation
- `segment-anything-2/` - SAM2 segmentation
- `VGGT/`, `SeedVR2/`, `LTX-2/` - Source-only engines (multi-view 3D, video restoration, SDR→HDR)
- `TRELLIS/` - Single-image 3D (Linux only, optional, own environment)

Downloaded by `fuk setup` into the shared CUSS bin folder: Real-ESRGAN and RIFE NCNN binaries.

## Installation

Release installs ship these trees already checked out and patched. In a git checkout:

```bash
fuk vendor sync     # clone missing trees at their pins and apply fuk/vendor/patches
fuk vendor status   # pin vs HEAD, patches applied
```

`./setup.sh` runs `fuk vendor sync` for you. Bump a pin by editing the manifest, then re-run
the fixed-seed regression matrix.
