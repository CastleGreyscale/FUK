"""
TRELLIS.2 worker: runs INSIDE the isolated TRELLIS.2 environment.

Never imported by FUK. trellis_backend launches it as a subprocess with the
interpreter at vendor/TRELLIS2_ENV/env/bin/python, because TRELLIS.2 needs
torch 2.6/cu126 plus CUDA extensions (CuMesh, FlexGEMM, o-voxel, nvdiffrast)
that would conflict with the main venv's torch (see install_trellis2_env.sh).

Protocol (the same as trellis_worker.py)
    argv[1]   path to a JSON job file
    stdout    human-readable progress, streamed to FUK's console panel, plus
              one machine-readable line:  __TRELLIS_RESULT__ {json}
    exit 0    success

Job file keys: image, output_dir, weights, trellis_src, export_formats, seed,
steps, cfg_strength, resolution (512 | 1024 | 1536), decimation_target,
texture_size, rembg_model, low_vram.

Output differs from v1's in two ways. The GLB carries a full PBR material
(base colour + alpha, and a metallic/roughness texture) instead of baked
albedo alone. And there is no PLY: TRELLIS.2 decodes straight to a textured
voxel mesh with no Gaussian splat stage, so a requested PLY is reported as
skipped.
"""

import json
import os
import sys
import time
import traceback
from pathlib import Path

# Matches trellis_worker.RESULT_MARKER. Not imported from there: this file
# runs in a different interpreter and must not depend on FUK's modules.
RESULT_MARKER = "__TRELLIS_RESULT__"

# Upstream's own recommendation for this pipeline: it lets the allocator
# reuse fragmented blocks between the 512 and 1024 cascade stages.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Both attention configs read ATTN_BACKEND when trellis2 is first imported.
# Sparse attention accepts only 'xformers' or 'flash_attn'. The check imports
# the compiled extension, not just the package: a flash-attn wheel built for a
# different torch imports fine and then fails at the first forward pass.
if "ATTN_BACKEND" not in os.environ:
    try:
        import torch  # noqa: F401  (flash_attn_2_cuda links against libtorch)
        import flash_attn_2_cuda  # noqa: F401
        os.environ["ATTN_BACKEND"] = "flash_attn"
    except ImportError:
        os.environ["ATTN_BACKEND"] = "xformers"

# The resolutions the UI offers, mapped to upstream's pipeline types. The
# cascades sample shape at 512 first, then refine, which is what upstream's
# own demo uses; plain '1024' is skipped because the cascade beats it.
PIPELINE_TYPES = {512: "512", 1024: "1024_cascade", 1536: "1536_cascade"}

# Upstream's own default: nvdiffrast cannot rasterise more faces than this.
NVDIFFRAST_FACE_LIMIT = 16_777_216

DEFAULT_REMBG = "ZhengPeng7/BiRefNet"


def emit(message):
    print(f"[TRELLIS.2] {message}", flush=True)


def use_rembg_model(rembg_module, model_name):
    """Make pipeline.json's BiRefNet entry load `model_name` instead.

    TRELLIS.2-4B's pipeline.json names briaai/RMBG-2.0, which is gated and
    CC BY-NC 4.0. ZhengPeng7/BiRefNet is the same architecture under MIT.
    from_pretrained looks the class up on this module by name at load time,
    so replacing the attribute is enough, with no change to the weights or the
    vendored tree.
    """
    base = rembg_module.BiRefNet

    class ConfiguredBiRefNet(base):
        # from_pretrained calls this with pipeline.json's args, i.e.
        # model_name="briaai/RMBG-2.0" as a keyword. Accept and ignore it.
        def __init__(self, *args, **kwargs):
            super().__init__(model_name)

    rembg_module.BiRefNet = ConfiguredBiRefNet


def explain_gated(exc):
    """A readable message for the gated-repo failures this pipeline can hit."""
    text = f"{type(exc).__name__}: {exc}"
    if "dinov3" in text.lower() and ("Gated" in text or "401" in text or "403" in text):
        return ("DINOv3 (TRELLIS.2's image encoder) is a gated model. Request access at "
                "https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m , "
                "then log in on this machine with `hf auth login`.")
    if "Gated" in type(exc).__name__ or "GatedRepo" in text:
        return f"A gated Hugging Face model refused the download: {exc}"
    return None


def main():
    if len(sys.argv) < 2:
        print("usage: trellis2_worker.py <job.json>", file=sys.stderr)
        return 2

    job = json.loads(Path(sys.argv[1]).read_text())

    trellis_src = job.get("trellis_src")
    if trellis_src and trellis_src not in sys.path:
        sys.path.insert(0, trellis_src)

    image_path = Path(job["image"])
    output_dir = Path(job["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    export_formats = [f.lower() for f in job.get("export_formats", ["glb"])]

    resolution = int(job.get("resolution", 1024))
    if resolution not in PIPELINE_TYPES:
        raise ValueError(f"resolution must be one of {sorted(PIPELINE_TYPES)}, got {resolution}")
    pipeline_type = PIPELINE_TYPES[resolution]

    emit(f"attention backend: {os.environ['ATTN_BACKEND']}")

    from PIL import Image
    import torch
    from trellis2.pipelines import Trellis2ImageTo3DPipeline, rembg
    import o_voxel

    rembg_model = job.get("rembg_model") or DEFAULT_REMBG
    use_rembg_model(rembg, rembg_model)

    emit(f"loading weights: {job['weights']}")
    t0 = time.perf_counter()
    # A gated DINOv3 surfaces here; main()'s handler explains it.
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(job["weights"])
    # Low-VRAM mode moves each stage on and off the GPU as it runs. It is
    # upstream's default, and what lets the 4B model fit a 24 GB card.
    pipeline.low_vram = bool(job.get("low_vram", True))
    pipeline.cuda()
    emit(f"pipeline loaded in {time.perf_counter() - t0:.1f}s "
         f"(background removal: {rembg_model})")

    # An image with a real alpha channel skips background removal: the
    # pipeline uses the matte as given, so a SAM2 matte from FUK wins.
    image = Image.open(image_path).convert("RGBA")
    emit(f"input: {image_path.name} ({image.width}x{image.height})")

    steps = int(job.get("steps", 12))
    guidance = float(job.get("cfg_strength", 7.5))

    emit(f"sampling at {resolution} ({pipeline_type}), {steps} steps, guidance {guidance}…")
    t0 = time.perf_counter()
    meshes = pipeline.run(
        image,
        seed=int(job.get("seed", 42)),
        pipeline_type=pipeline_type,
        sparse_structure_sampler_params={"steps": steps, "guidance_strength": guidance},
        shape_slat_sampler_params={"steps": steps, "guidance_strength": guidance},
        # Texture guidance keeps pipeline.json's 1.0. The Guidance control
        # drives structure and shape only; upstream's demo exposes texture
        # guidance separately with the same 1.0 default.
        tex_slat_sampler_params={"steps": steps},
    )
    inference_seconds = time.perf_counter() - t0
    emit(f"generation complete in {inference_seconds:.1f}s")

    mesh = meshes[0]
    mesh.simplify(NVDIFFRAST_FACE_LIMIT)

    result = {
        "outputs": {},
        "inference_seconds": round(inference_seconds, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "pbr": True,
    }

    if "glb" in export_formats or "obj" in export_formats:
        raw_verts = int(mesh.vertices.shape[0])
        raw_faces = int(mesh.faces.shape[0])
        decimation_target = int(job.get("decimation_target", 500_000))
        texture_size = int(job.get("texture_size", 2048))
        emit(f"raw mesh: {raw_verts:,} vertices, {raw_faces:,} faces")
        emit(f"postprocessing mesh (target {decimation_target:,} faces, "
             f"texture {texture_size}px)…")

        t0 = time.perf_counter()
        # The remesh settings are upstream's own (example.py and app.py).
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=mesh.layout,
            voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=decimation_target,
            texture_size=texture_size,
            remesh=True,
            remesh_band=1,
            remesh_project=0,
            verbose=True,
        )
        if "glb" in export_formats:
            path = output_dir / "mesh.glb"
            # PNG textures, not upstream's WebP: EXT_texture_webp is not read
            # by every DCC a proxy mesh lands in.
            glb.export(str(path))
            result["outputs"]["glb"] = str(path)
            emit(f"wrote {path.name}")
        if "obj" in export_formats:
            path = output_dir / "mesh.obj"
            glb.export(str(path))
            result["outputs"]["obj"] = str(path)
            emit(f"wrote {path.name}")
        result["vertex_count"] = int(len(glb.vertices))
        result["face_count"] = int(len(glb.faces))
        emit(f"mesh postprocess took {time.perf_counter() - t0:.1f}s")

    if "ply" in export_formats:
        emit("PLY skipped: TRELLIS.2 has no Gaussian splat stage to export")

    result["has_mesh"] = "glb" in result["outputs"] or "obj" in result["outputs"]
    print(f"{RESULT_MARKER} {json.dumps(result)}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        traceback.print_exc()
        message = explain_gated(exc)
        if message:
            emit(f"ERROR: {message}")
        sys.exit(1)
