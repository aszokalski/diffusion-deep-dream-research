from dataclasses import dataclass
from typing import Any


@dataclass
class SaeConfig:
    """Configuration for Sparse Autoencoder (SAeUron-compatible schema)."""

    expansion_factor: int = 32
    normalize_decoder: bool = True
    num_latents: int = 0
    k: int = 32
    batch_topk: bool = False
    sample_topk: bool = False
    input_unit_norm: bool = False
    multi_topk: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any], drop_extra_fields: bool = True) -> "SaeConfig":
        """Construct a SaeConfig instance from a dictionary."""
        if not drop_extra_fields:
            return cls(**d)
        valid_keys = cls.__annotations__.keys()
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration fields into a dictionary."""
        return dict(self.__dict__)
