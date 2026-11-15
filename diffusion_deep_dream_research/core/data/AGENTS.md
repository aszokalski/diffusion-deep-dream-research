# Data Utilities Operational Guide (`diffusion_deep_dream_research/core/data/`)

## 1. Directory Purpose
`diffusion_deep_dream_research/core/data/` implements lightweight PyTorch `Dataset` primitives tailored for activation capture passes and channel-wise distributed execution.

## 2. Key Components and Files
- `unique_prompt_dataset.py`: `UniquePromptDataset(jsonl_file: Path)`:
  - Parses JSONL files (such as `UnlearnCanvasMetadata.jsonl`).
  - Extracts and deduplicates prompt strings from the `'text'` field.
  - Returns a sorted list of unique text prompts for batch generation.
- `index_dataset.py`: `IndexDataset(start_or_indices, end)`:
  - Wraps a contiguous integer range or an explicit list of channel IDs into a PyTorch `Dataset`.
  - Used in distributed stages (`s04_prior`, `s05_deep_dream`) to partition channel indexes across Fabric ranks via `fabric.setup_dataloaders()`.

## 3. Dependencies and Relationships
- Subclasses `torch.utils.data.Dataset`.
- Ingests JSONL metadata downloaded by `s00_provision`.
- Consumed by `stages/s01_capture.py` (`UniquePromptDataset`) and `stages/s04_prior.py` / `stages/s05_deep_dream.py` (`IndexDataset`).

## 4. Interfaces and Contracts
- Standard PyTorch `Dataset` interface: `__len__() -> int` and `__getitem__(index) -> Any`.
- `UniquePromptDataset` expects JSON lines containing `{"text": "..."}`.
- `IndexDataset` accepts either a list of integers `[1, 5, 23]` or range bounds `start_or_indices=0, end=1280`.

## 5. Operational Instructions for AI Agents
- **Preserve Clean Iteration**: Do not introduce heavy image decoding inside `UniquePromptDataset`; prompts are generated into latents dynamically by the diffusion pipeline.
- **SAE Multi-Domain Support**: When adding multi-domain datasets with 20% empty caption dropout, extend or subclass `UniquePromptDataset` to handle prompt replacement with `""` deterministically according to fixed seeds.
- **Verification**: Run `python -c "from diffusion_deep_dream_research.core.data.index_dataset import IndexDataset; ds = IndexDataset(0, 10); assert len(ds) == 10"` to verify.
