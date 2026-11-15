import json
from pathlib import Path
from typing import NamedTuple, Optional, Union

from huggingface_hub import snapshot_download
from safetensors.torch import load_model, save_model
import torch
import torch.nn as nn
import torch.nn.functional as F

from submodules.SAeUron.SAE.config import SaeConfig


class TopKResult(NamedTuple):
    """Top-k sparse activation values and indices."""

    top_acts: torch.Tensor
    top_indices: torch.Tensor


class Sae(nn.Module):
    """Offline SAeUron-compatible Sparse Autoencoder implementation."""

    def __init__(
        self,
        d_in: int,
        cfg: SaeConfig,
        device: Union[str, torch.device] = "cpu",
        dtype: Optional[torch.dtype] = None,
        decoder: bool = True,
    ):
        super().__init__()
        self.cfg = cfg
        self.d_in = d_in
        self.num_latents = cfg.num_latents or d_in * cfg.expansion_factor

        self.encoder = nn.Linear(d_in, self.num_latents, device=device, dtype=dtype)
        self.encoder.bias.data.zero_()

        self.W_dec: Optional[nn.Parameter] = (
            nn.Parameter(self.encoder.weight.data.clone()) if decoder else None
        )
        if decoder and self.cfg.normalize_decoder:
            self.set_decoder_norm_to_unit_norm()

        self.b_dec = nn.Parameter(torch.zeros(d_in, dtype=dtype, device=device))

    @staticmethod
    def load_from_hub(
        name: str,
        hookpoint: Optional[str] = None,
        device: Union[str, torch.device] = "cpu",
        decoder: bool = True,
    ) -> "Sae":
        """Download SAE weights from HuggingFace Hub and load them onto `device`."""
        repo_path = Path(
            snapshot_download(name, allow_patterns=f"{hookpoint}/*" if hookpoint else None)
        )
        if hookpoint:
            repo_path = repo_path / hookpoint
        elif not repo_path.joinpath("cfg.json").exists():
            raise FileNotFoundError("No config file found; try specifying a hookpoint.")
        return Sae.load_from_disk(repo_path, device=device, decoder=decoder)

    @staticmethod
    def load_from_disk(
        path: Union[Path, str],
        device: Union[str, torch.device] = "cpu",
        decoder: bool = True,
    ) -> "Sae":
        """Load SAE weights and configuration from a local directory."""
        path = Path(path)
        with open(path / "cfg.json", "r", encoding="utf-8") as f:
            cfg_dict = json.load(f)
            d_in = int(cfg_dict.pop("d_in"))
            cfg = SaeConfig.from_dict(cfg_dict, drop_extra_fields=True)

        sae = Sae(d_in, cfg, device=device, decoder=decoder)
        load_model(
            model=sae,
            filename=str(path / "sae.safetensors"),
            device=str(device),
            strict=decoder,
        )
        return sae

    def save_to_disk(self, destination: Union[Path, str]) -> None:
        """Persist SAE weights and configuration to disk."""
        dest = Path(destination)
        dest.mkdir(parents=True, exist_ok=True)
        cfg_payload = self.cfg.to_dict()
        cfg_payload["d_in"] = self.d_in
        with open(dest / "cfg.json", "w", encoding="utf-8") as f:
            json.dump(cfg_payload, f, indent=2)
        save_model(self, str(dest / "sae.safetensors"))

    def pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        """Compute non-negative pre-TopK SAE encoder activations."""
        target_dtype = self.encoder.weight.dtype
        if x.dtype != target_dtype:
            x = x.to(target_dtype)

        sae_in = x - self.b_dec
        if not sae_in.is_contiguous():
            sae_in = sae_in.contiguous()

        return F.relu(self.encoder(sae_in))

    def select_topk(
        self,
        latents: torch.Tensor,
        k: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> TopKResult:
        """Select Top-K activations along the feature dimension."""
        del batch_size
        eff_k = self.cfg.k if k is None else k
        top_acts, top_indices = torch.topk(latents, k=eff_k, dim=-1)
        return TopKResult(top_acts=top_acts, top_indices=top_indices)

    def encode(self, x: torch.Tensor) -> TopKResult:
        """Encode input activations into sparse Top-K SAE features."""
        return self.select_topk(self.pre_acts(x))

    def decode(self, top_acts: torch.Tensor, top_indices: torch.Tensor) -> torch.Tensor:
        """Reconstruct input space vectors from sparse Top-K activations."""
        if self.W_dec is None:
            raise RuntimeError("Decoder weights are not loaded (`decoder=False`).")
        dense = torch.zeros(
            *top_acts.shape[:-1],
            self.num_latents,
            device=top_acts.device,
            dtype=top_acts.dtype,
        )
        dense.scatter_(-1, top_indices, top_acts)
        return dense @ self.W_dec.to(top_acts.dtype) + self.b_dec.to(top_acts.dtype)

    def preprocess_input(self, x: torch.Tensor):
        """Flatten spatial inputs to `(N, d_in)` and optionally unit-normalize."""
        if x.dim() == 4:
            x = x.permute(0, 2, 3, 1)

        original_shape = x.shape
        x_flat = x.reshape(-1, original_shape[-1])
        if not x_flat.is_contiguous():
            x_flat = x_flat.contiguous()

        if self.cfg.input_unit_norm:
            x_mean = x_flat.mean(dim=-1, keepdim=True)
            x_centered = x_flat - x_mean
            x_std = x_centered.std(dim=-1, keepdim=True)
            x_norm = x_centered / (x_std + 1e-5)
            return x_norm, x_mean, x_std, original_shape

        return x_flat, None, None, original_shape

    @torch.no_grad()
    def set_decoder_norm_to_unit_norm(self) -> None:
        """Normalize decoder dictionary rows to unit L2 norm."""
        if self.W_dec is None:
            return
        eps = torch.finfo(self.W_dec.dtype).eps
        norm = torch.norm(self.W_dec.data, dim=1, keepdim=True)
        self.W_dec.data /= norm + eps
