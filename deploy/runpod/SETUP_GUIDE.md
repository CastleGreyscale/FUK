# FUK on RunPod: setup and launch guide

This takes you from nothing to running FUK video jobs on a rented GPU. It
assumes you have never used Docker or RunPod. Part 1 explains the moving parts,
Part 2 is one-time setup, Part 3 is what you do for each job, and Part 4 covers
problems.

Budget about an hour for the first setup, most of it waiting on uploads and
downloads. Each session after that takes about 5 minutes to get going.

---

## Part 1: The ideas, in five minutes

### Docker

- **Image**: a snapshot of a whole Linux install: OS, Python, torch, FUK's
  code, the vendored repos and patches, node modules. It's built once on your
  machine by running `setup.sh` inside a clean Ubuntu, and it never changes
  after that. Ours is about 8GB to download and 21GB unpacked.
- **Container**: a running copy of an image. Anything written inside a
  container is thrown away when it's deleted, unless it's written to a
  **volume** (a folder from outside that's plugged in).
- **Registry**: a website that stores images so other machines can download
  them. We use GitHub's, **GHCR** (`ghcr.io`). It's free and private by default.
- **Tag**: the label after the colon, as in `fuk-runpod:c18d29f`. `build.sh`
  tags every image with the git commit it was built from, and also with
  `latest`.

In short: you **build** the image on your machine, **push** it to GHCR, and
RunPod **pulls** it and runs it as a container on a machine with a big GPU.

### RunPod

- **Pod**: a rented machine running your container. You pay per second while
  it exists. A **terminated** pod is gone for good.
- **Template**: a saved pod recipe: which image, disk sizes, ports and
  environment variables. You set it up once and deploy from it each time.
- **Network volume**: a persistent disk that lives in **one datacenter**. It
  mounts at `/workspace` in any pod you attach it to, and outlives the pods.
  This is where your weights, configs, projects and outputs live.
  - It can only be attached **when the pod is created**, never later.
  - Pods that use it must run in its datacenter, so pick the datacenter for its
    GPUs.
- **Container disk**: the pod's own scratch disk. It's wiped when the pod is
  terminated. The image unpacks here.
- **Secure Cloud vs Community Cloud**: Secure Cloud is RunPod's own
  datacenters. Community Cloud is hosts run by third parties. For client
  footage, use **Secure Cloud**.

### How FUK runs on it

```
your machine                                  RunPod pod (in the volume's datacenter)
────────────                                  ────────────────────────────────────────
browser  →  http://localhost:3001
              │
              └── SSH tunnel ─────────────────→  FUK UI :3000  →  FUK backend :8000
                                                                      │
fukpod push / pull ── rsync over SSH ─────────→  /workspace/fuk  (network volume)
                                                   config  models  home(projects)  logs
```

Everything goes over **SSH**: the encrypted remote shell you'd use for any
server.

- FUK's UI is never put on a public URL. FUK has no login, so anyone with the
  address could use it.
- `fukpod ui` opens a private tunnel instead, and you browse to `localhost:3001`
  as if FUK were local. Port 3001 is used so it doesn't clash with your local
  FUK on 3000.

On the pod, **your home folder path is mirrored**. `/home/brad` on the pod is
linked onto the volume, so `~/Projects/projects/clientX` is the same path on
both machines. FUK project files store absolute paths, and this keeps them
working in both directions.

---

## Part 2: One-time setup

Do these in order. Each step says what you'll have when it's done.

### 2.1 Merge the RunPod branch (optional)

The deployment files are on the `runpod` branch. Either stay on it, or merge it:

```bash
cd ~/ai/fuk
git checkout main && git merge runpod
```

### 2.2 Create a GitHub token for the registry

GHCR won't accept your GitHub password. It needs a **personal access token**.

1. GitHub → your avatar → **Settings** → **Developer settings** →
   **Personal access tokens** → **Tokens (classic)** →
   **Generate new token (classic)**.
2. Name it `ghcr-fuk`, set an expiry, and tick **`write:packages`**. That also
   ticks `read:packages`. If pushes fail later with `permission_denied`, also
   tick **`repo`**, because packages are linked to your private repo.
3. Generate it and copy the token (`ghp_...`). GitHub shows it only once. Keep
   it in your password manager.

Make a **second** classic token with only **`read:packages`**, named
`runpod-pull`. RunPod uses this one to download the image. That way RunPod
never holds a token that can change your packages.

**Result:** two tokens, one for pushing and one for pulling.

### 2.3 Log Docker in to GHCR

```bash
echo 'ghp_YOUR_PUSH_TOKEN' | docker login ghcr.io -u CastleGreyscale --password-stdin
```

You should see `Login Succeeded`. Docker remembers this, so you only do it
again if the token expires.

### 2.4 Build and push the image

```bash
cd ~/ai/fuk
FUK_IMAGE=ghcr.io/castlegreyscale/fuk-runpod deploy/runpod/build.sh
```

- **First build:** 10–15 minutes. It runs all of `setup.sh` inside the image:
  the torch download, vendor clones and patches, SAM2 checkpoints, npm.
- **Later builds:** if you only changed files in `deploy/`, about a minute.
  Changes anywhere else in FUK rerun the install.
- **Commit first.** `build.sh` prints the tag it made, e.g. `c18d29f`. If you
  have uncommitted changes, the tag ends in `-dirty`, so commit before building
  an image you'll actually use.

Push it, using the tag `build.sh` printed:

```bash
docker push ghcr.io/castlegreyscale/fuk-runpod:c18d29f
docker push ghcr.io/castlegreyscale/fuk-runpod:latest
```

The first push uploads about 8GB. Later pushes only send the layers that
changed.

**Check:** GitHub → your profile → **Packages** shows `fuk-runpod`, marked
**Private**. If it says Public, open it → **Package settings** → change
visibility to private. The image contains FUK's source.

### 2.5 Install `fukpod` and set up your SSH key

```bash
ln -s ~/ai/fuk/deploy/runpod/fukpod ~/.local/bin/fukpod
fukpod help
```

`~/.local/bin` is already on your PATH.

Your SSH key (`~/.ssh/id_ed25519`) has a passphrase, and `fukpod` opens several
connections per command. Load the key into the SSH agent once per login so you
only type the passphrase once:

```bash
eval "$(ssh-agent -s)"     # skip if your desktop already runs an agent
ssh-add ~/.ssh/id_ed25519
```

Copy your **public** key. It ends in `.pub` and is safe to share:

```bash
cat ~/.ssh/id_ed25519.pub
```

### 2.6 Create the RunPod account and add credit

1. Sign up at runpod.io.
2. **Billing** → add credit. Pods stop when the balance hits $0. Pods with a
   network volume keep their data when that happens. $25–50 is plenty to start.
3. Optionally turn on auto-pay once you trust it.

### 2.7 Add your SSH key to RunPod

**Settings** → **SSH Public Keys** → paste the `.pub` line from 2.5 → Save.

RunPod hands every key on your account to every pod as `PUBLIC_KEY`. FUK's
image installs it at boot, so you can log in.

### 2.8 Add the credentials RunPod needs

Both of these live on RunPod's **Credentials** page (in older layouts, under
Settings).

**Hugging Face token (a secret).** Some of the models are gated, so downloads
need your HF account.

1. On huggingface.co → **Settings** → **Access Tokens** → create a token with
   the **Read** role.
2. While logged in, open the model pages you'll use (the Lightricks LTX-2.5
   repos) and accept any licence prompts. A token can't accept them for you.
3. In RunPod, go to **Credentials** → **Secrets** → **Create Secret**. Name it
   **`hf_token`** and paste the token as the value.

**Registry login (so RunPod can pull your private image).** Go to
**Credentials** → **Container Registry Auth** → add:

| Field | Value |
|---|---|
| Name | `ghcr` |
| Username | `CastleGreyscale` |
| Password | the **`runpod-pull`** token from 2.2 |

### 2.9 Create the network volume

**Storage** → **New Network Volume**.

| Field | Value |
|---|---|
| Datacenter | One that lists the GPU you want (H100 80GB is the target) **with good availability**. This is the most important choice: pods using this volume can only run there. |
| Name | `fuk` |
| Size | **150 GB**: the LTX set (~75–95GB) plus room for projects and outputs. You can grow it later; you can't shrink it. |

Cost: about $0.07/GB/month, so ~$10.50/month for 150GB, whether or not a pod
is running. Check RunPod's pricing page for current rates.

### 2.10 Create the pod template

**Templates** (or **My Templates**) → **New Template**.

| Field | Value | Why |
|---|---|---|
| Name | `fuk` | |
| Type | Pod | |
| Container image | `ghcr.io/castlegreyscale/fuk-runpod:latest` | Or pin a tag like `:c18d29f` to stay on a known build |
| Container registry credentials | `ghcr` (from 2.8) | The image is private |
| Container disk | **40 GB** | The image unpacks to ~21GB |
| Volume disk | **0** | We use the network volume instead |
| Volume mount path | `/workspace` | Where FUK expects its data |
| Expose HTTP ports | *(leave empty)* | Never publish FUK's UI |
| Expose TCP ports | **`22`** | SSH, which `fukpod` uses for everything. A new template leaves this blank, so add it. Without it, the Connect tab offers only a proxied `@ssh.runpod.io` command that `fukpod` can't use. |

**Environment variables:**

| Key | Value |
|---|---|
| `PUBLIC_KEY` | the whole line from `cat ~/.ssh/id_ed25519.pub` |
| `HF_TOKEN` | `{{ RUNPOD_SECRET_hf_token }}` |
| `FUK_PREFETCH` | `ltx2 ltx2:loras tool:ltx_hdr` |

- **`PUBLIC_KEY`:** RunPod doesn't inject your account's SSH key into a custom
  template, so put it here. Without it the pod's log says
  `WARNING: no PUBLIC_KEY` and SSH is refused.

- **`HF_TOKEN`:** type the value exactly as shown, braces included. RunPod
  substitutes the secret at boot.
- **`FUK_PREFETCH`:** tells the pod to download the LTX weights, its add-on
  LoRAs and the SDR→HDR weights. It starts when `fukpod push-config` lands your
  configs, or at boot if they're already on the volume. Files already present
  are skipped. Keep it set if you run without a network volume.

If there's a **Start command** field, leave it empty; the image has its own.

Save.

**One-time setup is done.**

---

## Part 3: Each session

### 3.1 Deploy a pod

1. **Pods** → **Deploy**.
2. Choose **Secure Cloud**.
3. **Network volume:** select `fuk`. The GPU list narrows to that datacenter.
4. **GPU:** H100 80GB (or A100 80GB / H200 if that's what's available).
5. **Template:** click *Change template* and choose `fuk`.
6. **CUDA version filter**, if offered under extra filters: choose **13.2** or
   higher. The image's torch build needs a host driver that supports CUDA 13.2.
   If that leaves no machines, see the CUDA entry in Part 4.
7. **Deploy**.

The first boot on a host downloads the image (8GB, a few minutes). After that,
FUK starts in under a minute.

Billing runs from now until you **terminate**.

### 3.2 Connect

On the pod, click **Connect** and find **SSH over exposed TCP**. It shows
something like:

```
ssh root@203.0.113.7 -p 40123 -i ~/.ssh/id_ed25519
```

Give `fukpod` the IP and port:

```bash
fukpod connect 203.0.113.7 40123
```

- **Success:** `backend: … running`, `frontend: running`, `health: ok`.
- **"Connection refused":** the pod is still booting. Wait 30 seconds and retry.

### 3.3 First time on this volume: push your configs

```bash
fukpod push-config
```

This sends your real FUK configs (models, LoRA list, defaults), plus your tags
and seeds. It rewrites paths for the pod, sets up the home-folder mirror, and
restarts FUK there. Run it again whenever you change configs locally.

Your workstation is the source of truth: this overwrites whatever config the
pod had.

### 3.4 Make sure the models are there

With `FUK_PREFETCH` set, `push-config` starts the downloads. Watch them:

```bash
fukpod downloads              # Ctrl+C to stop watching (the download carries on)
```

You're ready when it says `all jobs finished`. Without `FUK_PREFETCH`, either
run `fukpod prefetch ltx2 ltx2:loras tool:ltx_hdr`, or use the Models tab in
the UI.

On later pods with the same volume, the weights are already there, and this
step takes seconds.

### 3.5 Open the UI

```bash
fukpod ui
```

Leave that terminal open; it **is** the tunnel. Browse to
**http://localhost:3001**. It's FUK, running on the pod. Close the tunnel with
Ctrl+C, and reopen it any time.

### 3.6 Send your project up

In another terminal:

```bash
fukpod push ~/Projects/projects/clientX
```

In the UI, open the project at the **same path** you use at home. Open the
project **before** generating, so outputs land inside it: anything made with
no project open goes to the pod's default cache instead.

### 3.7 Work

Generate as usual. Useful while it runs:

```bash
fukpod status             # FUK up? GPU memory and utilisation
fukpod logs               # the server log (Ctrl+C to stop following)
fukpod restart            # if FUK gets stuck
fukpod ssh                # a shell on the pod, for poking around
```

### 3.8 Bring results back

```bash
fukpod pull ~/Projects/projects/clientX
```

This copies everything new in the project back to the same path locally. It
adds and updates files and deletes nothing.

### 3.9 Shut down: don't skip this

1. Pull your results (3.8).
2. In RunPod → **Pods** → your pod → **Terminate**.

Terminate rather than Stop. Everything worth keeping is on the network volume,
so the pod holds nothing you need. A stopped pod is tied to its machine, which
may not have the GPU free when you want to restart it, whereas a fresh deploy
can use any machine in the datacenter.

The volume keeps billing (about $10/month), but nothing else does.

### Session cheat sheet

```bash
ssh-add ~/.ssh/id_ed25519                       # once per login
# RunPod: Deploy → Secure Cloud → volume fuk → H100 → template fuk
fukpod connect <ip> <port>
fukpod ui                                       # → http://localhost:3001
fukpod push ~/Projects/projects/clientX
#   ...work...
fukpod pull ~/Projects/projects/clientX
# RunPod: Terminate
```

---

## Part 4: When something goes wrong

| Symptom | Likely cause / fix |
|---|---|
| Pod stuck on "pulling image" or an auth error | Registry credentials missing or wrong on the template (2.8, 2.10), or the `runpod-pull` token expired. |
| `fukpod connect`: *Permission denied (publickey)* | Check the pod's **Logs** tab. `WARNING: no PUBLIC_KEY` means the template is missing the `PUBLIC_KEY` env var (2.10); add it and redeploy. Otherwise the agent may not have your key: run `ssh-add ~/.ssh/id_ed25519`. |
| Connect tab shows only `ssh …@ssh.runpod.io`, with no IP or port | TCP port 22 isn't exposed in the template (2.10). That proxied SSH is a terminal only; `fukpod` needs the direct IP and port. |
| `fukpod connect`: *Connection refused* / timeout | Still booting, or TCP 22 isn't exposed in the template. |
| `connect` works but `health: not answering` | FUK crashed at start. `fukpod logs` shows why; `fukpod logs ui` for the frontend. |
| Generation fails with *CUDA driver version is insufficient* or `torch.cuda.is_available()` is False | The host's driver is too old for the image's CUDA 13.2 torch build. Deploy with the CUDA filter at 13.2+, or rebuild for older drivers: `FUK_TORCH_INDEX=cu126 FUK_IMAGE=ghcr.io/castlegreyscale/fuk-runpod deploy/runpod/build.sh`, then push. |
| Download fails with 401 / 403 | `HF_TOKEN` not set, or the model's licence not accepted on huggingface.co (2.8). |
| No H100s in your volume's datacenter | It happens. Try later, use another 80GB card there, or make a second volume in another datacenter (it needs its own downloads). |
| `fukpod push`: *not under /home/brad* | Only paths under your home folder can be synced. That's what keeps the mirrored paths valid. |
| `fukpod push`: *isn't mirroring $HOME yet* | Run `fukpod push-config` once on this volume. |
| You changed FUK code and the pod doesn't have it | The pod runs the image, not your working tree. Commit, rebuild (2.4), push, and deploy a new pod. |

Where things are on the pod, if you `fukpod ssh` in:

```
/opt/fuk                 FUK's code (from the image; edits here vanish with the pod)
/workspace/fuk/config    configs           /workspace/fuk/models   weights + loras/
/workspace/fuk/home      your mirrored ~   /workspace/fuk/logs     server.log ui.log prefetch.log
```

---

## Costs at a glance

Rough figures; check RunPod's pricing page for current rates.

| Item | Rate | When it bills |
|---|---|---|
| H100 80GB, Secure Cloud | a few $/hour | Only while a pod exists |
| Network volume, 150GB | ~$10.50/month | Always |
| GHCR storage | free | |
| Data in/out of RunPod | free | |

A good habit: deploy, work, pull, terminate. Never leave a pod running
overnight "just in case".
