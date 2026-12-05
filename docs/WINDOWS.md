# FUK on Windows

FUK runs natively on Windows 10/11 (64-bit) with an NVIDIA GPU. You don't need WSL, admin rights or Developer Mode, and you don't need to install Python yourself.

## Install

Open **PowerShell** (not as administrator) and run:

```powershell
irm https://github.com/CastleGreyscale/fuk/releases/latest/download/install.ps1 | iex
```

The installer:

1. Installs [uv](https://docs.astral.sh/uv/), which provides Python 3.12 and the packages.
2. Downloads the latest FUK release into `%LOCALAPPDATA%\cuss\apps\fuk\`.
3. Builds the environment with PyTorch for CUDA 13.2 (CUDA 12.6 if your driver is older than 580). The first install downloads about 6 GB.
4. Tries to add SageAttention (faster Wan video) through the unofficial `triton-windows` build. If that fails, FUK uses standard attention, which is slower but gives the same results.
5. Adds a `fuk` command (in `%LOCALAPPDATA%\cuss\bin`, added to your user PATH) and a **FUK** Start Menu entry.
6. Runs `fuk setup`, which asks where model weights go, then checks the install.

Then open a new terminal and run `fuk run`, or use the Start Menu entry.

## Things that differ from Linux

| | Windows |
|---|---|
| SageAttention | Optional (unofficial Triton build). `fuk doctor` shows WARN if it's missing. |
| Single-image 3D (TRELLIS) | Not available. Multi-view 3D (VGGT) works. |
| Long paths | Some model repos nest deeply. If `fuk doctor` warns about long paths, enable *Win32 long paths* (Group Policy, or registry `LongPathsEnabled = 1`, which needs admin once), then reboot. |
| ffmpeg | Downloaded by `fuk setup` (an LGPL build) if it isn't on your PATH. |

## Troubleshooting

Run `fuk doctor`. It checks the driver, the PyTorch build, the config, models, ffmpeg and the port, and explains each fix.

- **"PyTorch is the CPU-only build"** — run the install command again.
- **Driver too old** — update the NVIDIA driver to 580+, or install the CUDA 12.6 build: `$env:FUK_CUDA='cu126'; irm https://github.com/CastleGreyscale/fuk/releases/latest/download/install.ps1 | iex`
- **Port 8000 in use** — `fuk run --port 8010`, or `fuk config set port 8010` to make it stick.

## Appendix: WSL2

Native Windows is the supported path. If you prefer WSL2, the Linux installer works inside it. These notes cover disk placement and I/O speed.

This is for running FUK inside **WSL2** instead of natively: a real Linux kernel with native CUDA access, where the Linux installer runs unmodified.

> **WSL2 basics not covered here.** If you haven't installed WSL2 yet, Microsoft's official two-step guide covers it:
> [https://documentation.ubuntu.com/](https://documentation.ubuntu.com/wsl/stable/howto/install-ubuntu-wsl2/)
> Once you have a working Ubuntu terminal, come back here.

---

### The I/O problem you need to know about

WSL2 stores its Linux filesystem inside a virtual disk (`.vhdx` file) that lives on your **C: drive by default**. This works, but creates two performance issues for FUK specifically:

1. **C: drive space** — FUK models run 15–30 GB each. A modest working set (3–4 models) is 60–100 GB before outputs. Most people's C: drives can't absorb that comfortably.

2. **Cross-filesystem I/O penalty** — if your models are on a Windows drive (say `D:\ai\models`) and you access them from inside WSL via `/mnt/d/ai/models`, every file read crosses the WSL translation layer. For normal files this is unnoticeable. For loading 14B model shards at startup it is very noticeable — expect 2–4x slower cold load times compared to native.

The fix is to move WSL itself onto your larger drive so `~/` is physically on D: (or wherever your space is) at full native speed.

---

### Relocating WSL to another drive

Run the following in **PowerShell as Administrator**. Replace `D:\WSL\Ubuntu` with whatever path makes sense for your setup.

```powershell
# 1. Shut down WSL cleanly
wsl --shutdown

# 2. Export your current Ubuntu installation to a backup tarball
#    (this can take a few minutes depending on what you have installed)
wsl --export Ubuntu C:\Temp\ubuntu-backup.tar

# 3. Remove the current registration (does NOT delete the tarball you just made)
wsl --unregister Ubuntu

# 4. Re-import from the tarball into your preferred location
wsl --import Ubuntu D:\WSL\Ubuntu C:\Temp\ubuntu-backup.tar

# 5. Restore your default user (replace 'brad' with your WSL username)
ubuntu config --default-user [USERNAME]
```

After this, launch Ubuntu normally. Your home directory (`~/`) is now physically on D: and accessed at full speed. You can delete `C:\Temp\ubuntu-backup.tar` once you've confirmed everything works.

---

### Recommended FUK layout after relocation

With WSL on your large drive, keep everything inside the WSL filesystem:

```
~/
├── Projects/FUK/          ← git repo, setup.sh, venv
└── ai/
    └── models/            ← models_root in defaults.json
        ├── Qwen/
        ├── Wan-AI/
        └── loras/
```

Set `models_root` in `fuk/config/defaults.json` to an absolute Linux path:

```json
"models_root": "/home/<you>/ai/models"
```

**Avoid `/mnt/c/` or `/mnt/d/` paths for models.** Those paths work but you'll pay the cross-filesystem penalty every time the pipeline loads a model.

---

### VRAM note for laptops

On systems with integrated + discrete GPU, make sure WSL2 is using the discrete card. Check with:

```bash
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

If it shows the wrong GPU, set the preferred GPU for WSL in Windows **Graphics Settings → Hardware-accelerated GPU scheduling**.

---

### Everything else

Once WSL is set up and relocated, the standard install flow applies:

```bash
cd ~/Projects/FUK
bash setup.sh
```

No path translation, no Windows-specific flags, no changes to the codebase needed.
