# Models Configuration Operational Guide (`conf/models/`)

## 1. Directory Purpose
`conf/models/` provides asset configurations for diffusion foundation models, fine-tuned checkpoints, and Sparse Autoencoder (SAE) weights.

## 2. Key Components and Files
- `conf/models/stable_diffusion_v_1_4.yaml`: Base Stable Diffusion 1.4 model (`CompVis/stable-diffusion-v1-4` on Hugging Face).
- `conf/models/saeuron.yaml`: Pretrained SAeUron SAE checkpoint (`bcywinski/SAeUron` on Hugging Face; input dimension 1280 targeting `up_blocks.1.attentions.1`).
- `conf/models/style50.yaml`: Closed-set 50-style fine-tuned checkpoint (Google Drive folder asset) from arXiv:2605.08218.
- Target additions:
  - `conf/models/flux2_klein_4b.yaml`: `black-forest-labs/FLUX.2-klein-base-4B` base Rectified Flow DiT.
  - `conf/models/flux2_style50_lora.yaml`: Style50 LoRA adapter ($r=16$) for closed-set parity experiments.
  - `conf/models/flux2_sae.yaml`: First-party trained $32\times$ TopK SAE checkpoint for FLUX.2.

## 3. Dependencies and Relationships
- Consumed by `s00_provision` to download checkpoints to `${assets_dir}/${asset.name}`.
- Referenced in `conf/config.yaml` via `${models.style50}` or `${models.saeuron}`.
- Instantiated at runtime by `diffusers.StableDiffusionPipeline.from_pretrained` (or `Flux2Pipeline.from_pretrained`) and `Sae.load_from_disk`.
- Validated against `AssetConfig` in `config_schema.py`.

## 4. Interfaces and Contracts
- Each config file must inherit from `schema` (`defaults: [- schema, - _self_]`).
- Fields:
  - `name`: String identifier and local directory name under `${assets_dir}`.
  - `source_type`: `huggingface` (repo ID) or `gdrive` (Google Drive URL).
  - `url`: Hugging Face repo ID or GDrive URL.
  - `asset_type`: `model`.

## 5. Operational Instructions for AI Agents
- **Immutability of Baseline Models**: Keep `saeuron.yaml`, `stable_diffusion_v_1_4.yaml`, and `style50.yaml` unchanged to preserve backward compatibility.
- **FLUX.2 Configuration**: When adding FLUX.2, specify `source_type: huggingface` and `url: "black-forest-labs/FLUX.2-klein-base-4B"`.
- **Validation**: Check model configuration resolution via `python main.py models=saeuron --cfg job`.
