import ast
import inspect
import json
import os
from pathlib import Path
import shutil
from typing import Optional

import gdown
from huggingface_hub import HfApi, snapshot_download
from loguru import logger
from tqdm import tqdm

from diffusion_deep_dream_research.config.config_schema import (
    AssetSourceType,
    AssetType,
    ExperimentConfig,
)
from diffusion_deep_dream_research.utils.heartbeat import HeartbeatReporter

UNLEARN_CANVAS_OBJECTS: tuple[str, ...] = (
    "Architectures",
    "Bears",
    "Birds",
    "Butterfly",
    "Cats",
    "Dogs",
    "Fishes",
    "Flame",
    "Flowers",
    "Frogs",
    "Horses",
    "Human",
    "Jellyfish",
    "Rabbits",
    "Sandwiches",
    "Sea",
    "Statues",
    "Towers",
    "Trees",
    "Waterfalls",
)

UNLEARN_CANVAS_STYLES: tuple[str, ...] = (
    "Abstractionism",
    "Artist_Sketch",
    "Blossom_Season",
    "Bricks",
    "Byzantine",
    "Cartoon",
    "Cold_Warm",
    "Color_Fantasy",
    "Comic_Etch",
    "Crayon",
    "Cubism",
    "Dadaism",
    "Dapple",
    "Defoliation",
    "Early_Autumn",
    "Expressionism",
    "Fauvism",
    "French",
    "Glowing_Sunset",
    "Gorgeous_Love",
    "Greenfield",
    "Impressionism",
    "Ink_Art",
    "Joy",
    "Liquid_Dreams",
    "Magic_Cube",
    "Meta_Physics",
    "Meteor_Shower",
    "Monet",
    "Mosaic",
    "Neon_Lines",
    "On_Fire",
    "Pastel",
    "Pencil_Drawing",
    "Picasso",
    "Pointillism",
    "Pop_Art",
    "Red_Blue_Ink",
    "Rust",
    "Sponge_Dabbed",
    "Structuralism",
    "Superstring",
    "Surrealism",
    "Ukiyoe",
    "Van_Gogh",
    "Vibrant_Flow",
    "Warm_Love",
    "Warm_Smear",
    "Watercolor",
    "Winter",
)


def _is_asset_complete(asset) -> bool:
    if not os.path.exists(asset.path):
        return False
    if os.path.isfile(asset.path) and os.path.getsize(asset.path) == 0:
        return False
    if os.path.isdir(asset.path):
        if not os.listdir(asset.path):
            return False
        if (
            asset.asset_type == AssetType.model
            and asset.source_type == AssetSourceType.gdrive
            and not os.path.exists(os.path.join(asset.path, "model_index.json"))
        ):
            return False
    return True


def _download_style50_from_hf(target_path: Path) -> None:
    """Download the Diffusers `style50` checkpoint from HuggingFace fallback mirror."""
    staging_dir = target_path.parent / ".tmp_style50_hf"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    try:
        snapshot_download(
            repo_id="NormalUhr/UnlearnCanvas-ckpts",
            local_dir=staging_dir,
            repo_type="model",
            allow_patterns=["*style50/*"],
            ignore_patterns=[
                "cls_model/*",
                "*.pth",
                "*.ckpt",
                "*.msgpack",
                "*.h5",
                "*.ot",
                "*.onnx",
                "*unet_ema*",
                "*non_ema*",
            ],
        )
        matches = list(staging_dir.rglob("model_index.json"))
        if not matches:
            raise RuntimeError(
                "HuggingFace mirror NormalUhr/UnlearnCanvas-ckpts did not contain model_index.json"
            )
        source_root = matches[0].parent
        if target_path.exists():
            shutil.rmtree(target_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source_root), str(target_path))
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)


def _format_unlearn_canvas_prompt(style_raw: str, obj_raw: str) -> str:
    """Format a canonical UnlearnCanvas prompt from style and object identifiers."""
    style = style_raw.replace("_", " ")
    obj = obj_raw.replace("_", " ")
    return f"An {obj} image in {style} style."


def _build_style_object_prompts(
    styles: tuple[str, ...] | list[str] | set[str],
    objects: tuple[str, ...] | list[str] | set[str],
) -> set[str]:
    """Generate the Cartesian product of formatted UnlearnCanvas prompts."""
    return {
        _format_unlearn_canvas_prompt(style, obj)
        for style in styles
        for obj in objects
    }


def _write_prompts_jsonl(prompts: set[str], tmp_output: Path, target_path: Path) -> None:
    """Write sorted `{"text": ...}` JSONL lines atomically to `target_path`."""
    with tmp_output.open("w", encoding="utf-8") as handle:
        for prompt in sorted(prompts):
            handle.write(json.dumps({"text": prompt}) + "\n")
    tmp_output.replace(target_path)


def _extract_str_list_literal(node: ast.AST) -> list[str]:
    """Safely evaluate a literal list/tuple/set of non-empty strings from an AST node."""
    try:
        value = ast.literal_eval(node)
    except Exception:
        return []
    if not isinstance(value, (list, tuple, set)):
        return []
    return [item for item in value if isinstance(item, str) and item.strip()]


def _extract_prompts_from_saeuron_checkout(saeuron_dir: Path) -> set[str]:
    """Extract UnlearnCanvas prompts from a checked-out SAeUron submodule via JSONL or AST."""
    if not saeuron_dir.is_dir():
        return set()

    for jsonl_file in sorted(saeuron_dir.rglob("*.jsonl")):
        prompts: set[str] = set()
        try:
            lines = jsonl_file.read_text(encoding="utf-8").splitlines()
        except Exception:
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            text = row.get("text") if isinstance(row, dict) else None
            if isinstance(text, str) and text.strip():
                prompts.add(text)
        if prompts:
            return prompts

    py_candidates = sorted(
        p
        for p in saeuron_dir.rglob("*.py")
        if p.name == "const.py" or "UnlearnCanvas_resources" in p.parts
    )
    for py_file in py_candidates:
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        themes: list[str] = []
        classes: list[str] = []
        for stmt in tree.body:
            if not isinstance(stmt, ast.Assign):
                continue
            for target in stmt.targets:
                if not isinstance(target, ast.Name):
                    continue
                if target.id == "theme_available":
                    themes = _extract_str_list_literal(stmt.value)
                elif target.id == "class_available":
                    classes = _extract_str_list_literal(stmt.value)
        filtered_themes = [
            t for t in themes if t.lower() not in {"seed_image", "seed_images"}
        ]
        if filtered_themes:
            objects = classes or UNLEARN_CANVAS_OBJECTS
            return _build_style_object_prompts(filtered_themes, objects)

    return set()


def _extract_style_names_from_archives(files: list[str]) -> list[str]:
    """Infer style names from HuggingFace archive filenames if a repo uses per-style archives."""
    ignored_stems = {
        "seed_image",
        "seed_images",
        "unlearncanvas",
        "data",
        "images",
        "train",
        "test",
    }
    archive_exts = (".tar.gz", ".tgz", ".tar", ".zip")
    styles: list[str] = []
    for file_path in files:
        name = Path(file_path).name
        if name.startswith("."):
            continue
        lower = name.lower()
        matched_ext = next((ext for ext in archive_exts if lower.endswith(ext)), None)
        if matched_ext is None:
            continue
        stem = name[: -len(matched_ext)]
        if stem and stem.lower() not in ignored_stems:
            styles.append(stem)
    return styles


def _download_unlearn_canvas_metadata_from_hf(
    target_path: Path,
    project_root: Optional[Path] = None,
    *,
    allow_canonical_fallback: bool = True,
) -> None:
    """Download or synthesize `UnlearnCanvasMetadata.jsonl` from HF, SAeUron, or taxonomy."""
    staging_dir = target_path.parent / ".tmp_unlearn_canvas_hf"
    tmp_output = target_path.with_suffix(".jsonl.tmp")
    candidate_repos = ("quickjkee/unlearn_canvas", "OPTML-Group/UnlearnCanvas")
    image_exts = {".jpg", ".jpeg", ".png", ".webp"}
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    try:
        for repo_id in candidate_repos:
            try:
                files = list(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
            except Exception as exc:
                logger.warning(f"HuggingFace dataset listing failed for {repo_id}: {exc}")
                continue

            # Tier 1a: Direct *metadata.jsonl with `text` field
            metadata_files = [f for f in files if f.lower().endswith("metadata.jsonl")]
            if metadata_files:
                chosen = metadata_files[0]
                snapshot_download(
                    repo_id=repo_id,
                    local_dir=staging_dir,
                    repo_type="dataset",
                    allow_patterns=[chosen],
                )
                staged_file = staging_dir / chosen
                if staged_file.is_file() and staged_file.stat().st_size > 0:
                    first_line = next(
                        (
                            ln
                            for ln in staged_file.read_text(encoding="utf-8").splitlines()
                            if ln.strip()
                        ),
                        "",
                    )
                    try:
                        first_row = json.loads(first_line)
                    except Exception:
                        first_row = {}
                    if isinstance(first_row, dict) and "text" in first_row:
                        shutil.copyfile(staged_file, tmp_output)
                        tmp_output.replace(target_path)
                        return

            # Tier 1b: Loose <Style>/<Object>/<idx>.<ext> image tree
            prompts: set[str] = set()
            for file_path in files:
                path_obj = Path(file_path)
                if path_obj.suffix.lower() not in image_exts or len(path_obj.parts) < 3:
                    continue
                style_raw, obj_raw = path_obj.parts[-3], path_obj.parts[-2]
                if style_raw.lower() in {"seed_image", "seed_images"} or any(
                    part.startswith(".") for part in path_obj.parts
                ):
                    continue
                prompts.add(_format_unlearn_canvas_prompt(style_raw, obj_raw))

            if prompts:
                _write_prompts_jsonl(prompts, tmp_output, target_path)
                return

            # Tier 1c: Per-style archive files (>= 10 distinct styles)
            archive_styles = _extract_style_names_from_archives(files)
            if len(archive_styles) >= 10:
                _write_prompts_jsonl(
                    _build_style_object_prompts(archive_styles, UNLEARN_CANVAS_OBJECTS),
                    tmp_output,
                    target_path,
                )
                return

            logger.debug(f"Repo {repo_id} sample files: {files[:10]}")

        # Tier 2: Checked-out submodules/SAeUron taxonomy
        resolved_root = project_root or Path(__file__).resolve().parents[2]
        saeuron_prompts = _extract_prompts_from_saeuron_checkout(
            resolved_root / "submodules" / "SAeUron"
        )
        if saeuron_prompts:
            logger.info(
                "Synthesizing UnlearnCanvasMetadata.jsonl from submodules/SAeUron taxonomy."
            )
            _write_prompts_jsonl(saeuron_prompts, tmp_output, target_path)
            return

        # Tier 3: Canonical UnlearnCanvas Style50 x 20-object taxonomy
        if allow_canonical_fallback:
            logger.warning(
                "Falling back to canonical UnlearnCanvas Style50 x 20-object prompt taxonomy."
            )
            _write_prompts_jsonl(
                _build_style_object_prompts(UNLEARN_CANVAS_STYLES, UNLEARN_CANVAS_OBJECTS),
                tmp_output,
                target_path,
            )
            return

        raise RuntimeError(
            "Unable to download or reconstruct UnlearnCanvasMetadata.jsonl from HuggingFace mirrors."
        )
    finally:
        if tmp_output.exists():
            tmp_output.unlink()
        if staging_dir.exists():
            shutil.rmtree(staging_dir)


def run_provision(config: ExperimentConfig):
    logger.debug(f"Creating models directory at: {config.assets_dir}")
    os.makedirs(config.assets_dir, exist_ok=True)

    is_cluster = config.infrastructure_name in ("athena", "brev")
    heartbeat = HeartbeatReporter.from_config(config)
    logger.debug(f"Running on cluster: {is_cluster}")
    for asset in tqdm((config.models | config.datasets).values(), desc="Pulling models and datasets", mininterval=30 if is_cluster else 0.1):
        heartbeat.touch(note=f"provision:check:{asset.name}", force=True)
        if _is_asset_complete(asset):
            logger.info(f"{asset.name} already exists. Skipping download.")
            continue
        if os.path.exists(asset.path):
            logger.warning(f"{asset.name} directory exists at {asset.path} but appears incomplete; re-downloading.")

        logger.info(f"Downloading {asset.name}...")

        if asset.source_type == AssetSourceType.gdrive:
            if "folders" in asset.url:
                folder_kwargs = {
                    "url": asset.url,
                    "output": str(asset.path),
                    "quiet": is_cluster,
                }
                if "remaining_ok" in inspect.signature(gdown.download_folder).parameters:
                    folder_kwargs["remaining_ok"] = True
                try:
                    gdown.download_folder(**folder_kwargs)
                except Exception as exc:
                    logger.warning(f"gdown folder download failed for {asset.name}: {exc}")
                if not _is_asset_complete(asset) and asset.name == "style50":
                    logger.warning(
                        "Google Drive folder download for style50 incomplete; falling back to "
                        "HuggingFace mirror NormalUhr/UnlearnCanvas-ckpts."
                    )
                    _download_style50_from_hf(Path(asset.path))
            else:
                download_kwargs = {
                    "url": asset.url,
                    "output": str(asset.path),
                    "quiet": is_cluster,
                }
                if "fuzzy" in inspect.signature(gdown.download).parameters:
                    download_kwargs["fuzzy"] = True
                Path(asset.path).parent.mkdir(parents=True, exist_ok=True)
                try:
                    gdown.download(**download_kwargs)
                except Exception as exc:
                    logger.warning(f"gdown file download failed for {asset.name}: {exc}")
                if (
                    not _is_asset_complete(asset)
                    and asset.name == "UnlearnCanvasMetadata.jsonl"
                ):
                    logger.warning(
                        "Google Drive file download for UnlearnCanvasMetadata.jsonl incomplete; "
                        "falling back to HuggingFace dataset mirror."
                    )
                    _download_unlearn_canvas_metadata_from_hf(
                        Path(asset.path),
                        project_root=getattr(config, "project_root", None),
                    )
        elif asset.source_type == AssetSourceType.huggingface:
            snapshot_download(
                repo_id=asset.url,
                local_dir=asset.path,
                repo_type=asset.asset_type.value,
                ignore_patterns=["*.ckpt", "*.msgpack", "*.h5", "*.ot", "*.onnx", "*non_ema*"],
            )
        else:
            raise ValueError(f"Unknown model type: {asset.source_type}")

        if not _is_asset_complete(asset):
            raise RuntimeError(
                f"Asset {asset.name} at {asset.path} is missing or incomplete after download."
            )

        heartbeat.touch(note=f"provision:done:{asset.name}", force=True)
        logger.info(f"Downloaded {asset.name} to {asset.path}")

    logger.info("Finished provisioning.")