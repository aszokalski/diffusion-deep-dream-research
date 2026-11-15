# Dataset Configuration Operational Guide (`conf/datasets/`)

## 1. Directory Purpose
`conf/datasets/` defines dataset assets, their acquisition sources (Google Drive or Hugging Face), and storage paths for use in the diffusion capture stage (`s01_capture`) and SAE training stages.

## 2. Key Components and Files
- `conf/datasets/unlearn_canvas.yaml`: Dataset configuration for the UnlearnCanvas metadata benchmark:
  - `name`: `UnlearnCanvasMetadata.jsonl`
  - `source_type`: `gdrive` (Google Drive file)
  - `url`: Direct sharing URL
  - `asset_type`: `dataset`
- Target additions:
  - `conf/datasets/sae_multidomain.yaml`: Multi-domain dataset configuration (~70k prompts: MS-COCO, WikiArt, PartiPrompts, DTD) with 20% empty caption dropout.

## 3. Dependencies and Relationships
- Consumed by `s00_provision` to download assets to `${assets_dir}/${asset.name}` via `diffusion_deep_dream_research/stages/s00_provision.py`.
- Consumed by `s01_capture` through `config.stages.capture.prompt_dataset` to instantiate `UniquePromptDataset`.
- Validated against `AssetConfig` dataclass in `diffusion_deep_dream_research/config/config_schema.py`.

## 4. Interfaces and Contracts
- Must include `defaults: [- schema, - _self_]` to bind against Hydra ConfigStore schema `AssetConfig`.
- Attributes required:
  - `name`: string identifier and folder/file name on disk.
  - `source_type`: enum `AssetSourceType` (`huggingface` or `gdrive`).
  - `url`: remote download link or repo ID.
  - `path`: defaults to `${assets_dir}/${.name}`.
  - `asset_type`: enum `AssetType` (`dataset` or `model`).

## 5. Operational Instructions for AI Agents
- **Preserve UnlearnCanvas**: Do not edit `unlearn_canvas.yaml` to ensure reproducibility with the author's original benchmark.
- **Dataset Expansion**: When creating new dataset configs, ensure URLs are verified and `source_type` matches the acquisition handler in `s00_provision.py`.
- **Validation**: Verify configuration syntax with `python main.py datasets=unlearn_canvas --cfg job`.
