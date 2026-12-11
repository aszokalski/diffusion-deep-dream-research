"""14-dimensional whole-pipeline evolutionary genome for s04_prior + s05_deep_dream."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Literal, Optional

import numpy as np

SteerTimestepsMode = Literal["active_timesteps", "activity_peaks", "all_timesteps"]

STEER_TIMESTEPS_MODES: tuple[SteerTimestepsMode, ...] = (
    "active_timesteps",
    "activity_peaks",
    "all_timesteps",
)

GENOME_DIM: int = 14

_STEER_STRENGTH_MIN: float = 25.0
_STEER_STRENGTH_MAX: float = 2500.0
_LOG_STEER_STRENGTH_MIN: float = math.log10(_STEER_STRENGTH_MIN)
_LOG_STEER_STRENGTH_MAX: float = math.log10(_STEER_STRENGTH_MAX)

_PRIOR_GUIDANCE_MIN: float = 1.0
_PRIOR_GUIDANCE_MAX: float = 15.0

_PRIOR_STEPS_MIN: int = 15
_PRIOR_STEPS_MAX: int = 50

_LR_MIN: float = 0.001
_LR_MAX: float = 0.30
_LOG_LR_MIN: float = math.log10(_LR_MIN)
_LOG_LR_MAX: float = math.log10(_LR_MAX)

_NUM_STEPS_MIN: int = 20
_NUM_STEPS_MAX: int = 300

_JITTER_MIN: int = 0
_JITTER_MAX: int = 8

_ROTATE_MIN: float = 0.0
_ROTATE_MAX: float = 15.0

_SCALE_MIN: float = 1.00
_SCALE_MAX: float = 1.25

_SIGMA_START_MIN: float = 0.0
_SIGMA_START_MAX: float = 3.0

_SIGMA_END_MIN: float = 0.0
_SIGMA_END_MAX: float = 0.8

_TV_MIN: float = 0.0
_TV_MAX: float = 3.0

_RANGE_MIN: float = 0.0
_RANGE_MAX: float = 2.5

_MODE_TO_UNIT: dict[SteerTimestepsMode, float] = {
    "active_timesteps": 0.0,
    "activity_peaks": 0.5,
    "all_timesteps": 1.0,
}


def _decode_timesteps_mode(value: float) -> SteerTimestepsMode:
    if value < 1.0 / 3.0:
        return "active_timesteps"
    if value < 2.0 / 3.0:
        return "activity_peaks"
    return "all_timesteps"


@dataclass
class WholePipelineGenome:
    """14D joint genome spanning Phase 1 (`s04_prior`) and Phase 2 (`s05_deep_dream`)."""

    # Phase 1: s04_prior (4 dims)
    steer_strength_scale_sae: float = 500.0
    steer_timesteps_mode: SteerTimestepsMode = "active_timesteps"
    prior_guidance_scale: float = 5.0
    prior_num_inference_steps: int = 28

    # Phase 2: s05_deep_dream (10 dims)
    learning_rate: float = 0.05
    num_steps: int = 100
    jitter_max: int = 2
    rotate_max: float = 5.0
    scale_max: float = 1.10
    use_gradient_spectral_filtering: bool = True
    gradient_smoothing_sigma_start: float = 0.5
    gradient_smoothing_sigma_end: float = 0.0
    total_variation_penalty_weight: float = 0.5
    range_penalty_weight: float = 0.5

    def __post_init__(self) -> None:
        self.steer_strength_scale_sae = float(self.steer_strength_scale_sae)
        if isinstance(self.steer_timesteps_mode, Enum):
            mode_val = self.steer_timesteps_mode.value
        else:
            mode_val = str(self.steer_timesteps_mode)
        if mode_val not in STEER_TIMESTEPS_MODES:
            raise ValueError(
                f"Invalid steer_timesteps_mode={mode_val!r}; "
                f"expected one of {STEER_TIMESTEPS_MODES}."
            )
        self.steer_timesteps_mode = mode_val  # type: ignore[assignment]
        self.prior_guidance_scale = float(self.prior_guidance_scale)
        self.prior_num_inference_steps = int(self.prior_num_inference_steps)

        self.learning_rate = float(self.learning_rate)
        self.num_steps = int(self.num_steps)
        self.jitter_max = int(self.jitter_max)
        self.rotate_max = float(self.rotate_max)
        self.scale_max = float(self.scale_max)
        self.use_gradient_spectral_filtering = bool(self.use_gradient_spectral_filtering)
        self.gradient_smoothing_sigma_start = float(self.gradient_smoothing_sigma_start)
        self.gradient_smoothing_sigma_end = float(self.gradient_smoothing_sigma_end)
        self.total_variation_penalty_weight = float(self.total_variation_penalty_weight)
        self.range_penalty_weight = float(self.range_penalty_weight)

        if not math.isfinite(self.steer_strength_scale_sae) or self.steer_strength_scale_sae <= 0:
            raise ValueError(
                f"steer_strength_scale_sae must be positive and finite, "
                f"got {self.steer_strength_scale_sae}."
            )
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError(
                f"learning_rate must be positive and finite, got {self.learning_rate}."
            )

    def to_vector(self) -> np.ndarray:
        """Encode the 14 genome parameters into a normalized float64 vector in `[0.0, 1.0]^14`."""
        vec = np.array(
            [
                (math.log10(self.steer_strength_scale_sae) - _LOG_STEER_STRENGTH_MIN)
                / (_LOG_STEER_STRENGTH_MAX - _LOG_STEER_STRENGTH_MIN),
                _MODE_TO_UNIT[self.steer_timesteps_mode],
                (self.prior_guidance_scale - _PRIOR_GUIDANCE_MIN)
                / (_PRIOR_GUIDANCE_MAX - _PRIOR_GUIDANCE_MIN),
                (self.prior_num_inference_steps - _PRIOR_STEPS_MIN)
                / float(_PRIOR_STEPS_MAX - _PRIOR_STEPS_MIN),
                (math.log10(self.learning_rate) - _LOG_LR_MIN) / (_LOG_LR_MAX - _LOG_LR_MIN),
                (self.num_steps - _NUM_STEPS_MIN) / float(_NUM_STEPS_MAX - _NUM_STEPS_MIN),
                (self.jitter_max - _JITTER_MIN) / float(_JITTER_MAX - _JITTER_MIN),
                (self.rotate_max - _ROTATE_MIN) / (_ROTATE_MAX - _ROTATE_MIN),
                (self.scale_max - _SCALE_MIN) / (_SCALE_MAX - _SCALE_MIN),
                1.0 if self.use_gradient_spectral_filtering else 0.0,
                (self.gradient_smoothing_sigma_start - _SIGMA_START_MIN)
                / (_SIGMA_START_MAX - _SIGMA_START_MIN),
                (self.gradient_smoothing_sigma_end - _SIGMA_END_MIN)
                / (_SIGMA_END_MAX - _SIGMA_END_MIN),
                (self.total_variation_penalty_weight - _TV_MIN) / (_TV_MAX - _TV_MIN),
                (self.range_penalty_weight - _RANGE_MIN) / (_RANGE_MAX - _RANGE_MIN),
            ],
            dtype=np.float64,
        )
        return np.clip(vec, 0.0, 1.0)

    @classmethod
    def from_vector(cls, vector: np.ndarray) -> "WholePipelineGenome":
        """Decode a normalized 14D vector (clamped to `[0.0, 1.0]`) back into a genome.

        Ensures `gradient_smoothing_sigma_end <= gradient_smoothing_sigma_start`.
        """
        raw = np.asarray(vector, dtype=np.float64)
        if raw.shape != (GENOME_DIM,):
            raise ValueError(f"Expected 1D vector of shape ({GENOME_DIM},), got {raw.shape}.")
        if np.any(np.isnan(raw)):
            raise ValueError("Genome vector must not contain NaN values.")

        v = np.clip(raw, 0.0, 1.0)

        steer_strength = float(
            10.0
            ** (
                _LOG_STEER_STRENGTH_MIN
                + float(v[0]) * (_LOG_STEER_STRENGTH_MAX - _LOG_STEER_STRENGTH_MIN)
            )
        )
        steer_strength = min(max(steer_strength, _STEER_STRENGTH_MIN), _STEER_STRENGTH_MAX)

        steer_mode = _decode_timesteps_mode(float(v[1]))
        prior_guidance = float(
            _PRIOR_GUIDANCE_MIN + float(v[2]) * (_PRIOR_GUIDANCE_MAX - _PRIOR_GUIDANCE_MIN)
        )
        prior_steps = int(
            round(_PRIOR_STEPS_MIN + float(v[3]) * (_PRIOR_STEPS_MAX - _PRIOR_STEPS_MIN))
        )
        prior_steps = min(max(prior_steps, _PRIOR_STEPS_MIN), _PRIOR_STEPS_MAX)

        lr = float(10.0 ** (_LOG_LR_MIN + float(v[4]) * (_LOG_LR_MAX - _LOG_LR_MIN)))
        lr = min(max(lr, _LR_MIN), _LR_MAX)

        num_steps = int(round(_NUM_STEPS_MIN + float(v[5]) * (_NUM_STEPS_MAX - _NUM_STEPS_MIN)))
        num_steps = min(max(num_steps, _NUM_STEPS_MIN), _NUM_STEPS_MAX)

        jitter = int(round(_JITTER_MIN + float(v[6]) * (_JITTER_MAX - _JITTER_MIN)))
        jitter = min(max(jitter, _JITTER_MIN), _JITTER_MAX)

        rotate = float(_ROTATE_MIN + float(v[7]) * (_ROTATE_MAX - _ROTATE_MIN))
        scale = float(_SCALE_MIN + float(v[8]) * (_SCALE_MAX - _SCALE_MIN))
        use_spectral = bool(float(v[9]) >= 0.5)

        sigma_start = float(
            _SIGMA_START_MIN + float(v[10]) * (_SIGMA_START_MAX - _SIGMA_START_MIN)
        )
        sigma_end_raw = float(_SIGMA_END_MIN + float(v[11]) * (_SIGMA_END_MAX - _SIGMA_END_MIN))
        sigma_end = min(sigma_end_raw, sigma_start)

        tv_weight = float(_TV_MIN + float(v[12]) * (_TV_MAX - _TV_MIN))
        range_weight = float(_RANGE_MIN + float(v[13]) * (_RANGE_MAX - _RANGE_MIN))

        return cls(
            steer_strength_scale_sae=steer_strength,
            steer_timesteps_mode=steer_mode,
            prior_guidance_scale=prior_guidance,
            prior_num_inference_steps=prior_steps,
            learning_rate=lr,
            num_steps=num_steps,
            jitter_max=jitter,
            rotate_max=rotate,
            scale_max=scale,
            use_gradient_spectral_filtering=use_spectral,
            gradient_smoothing_sigma_start=sigma_start,
            gradient_smoothing_sigma_end=sigma_end,
            total_variation_penalty_weight=tv_weight,
            range_penalty_weight=range_weight,
        )

    @classmethod
    def sample_random(cls, rng: np.random.Generator) -> "WholePipelineGenome":
        """Sample a random valid genome respecting each parameter's domain and distribution."""
        steer_strength = float(
            10.0 ** rng.uniform(_LOG_STEER_STRENGTH_MIN, _LOG_STEER_STRENGTH_MAX)
        )
        steer_mode = STEER_TIMESTEPS_MODES[int(rng.integers(0, len(STEER_TIMESTEPS_MODES)))]
        prior_guidance = float(rng.uniform(_PRIOR_GUIDANCE_MIN, _PRIOR_GUIDANCE_MAX))
        prior_steps = int(rng.integers(_PRIOR_STEPS_MIN, _PRIOR_STEPS_MAX + 1))

        lr = float(10.0 ** rng.uniform(_LOG_LR_MIN, _LOG_LR_MAX))
        num_steps = int(rng.integers(_NUM_STEPS_MIN, _NUM_STEPS_MAX + 1))
        jitter = int(rng.integers(_JITTER_MIN, _JITTER_MAX + 1))
        rotate = float(rng.uniform(_ROTATE_MIN, _ROTATE_MAX))
        scale = float(rng.uniform(_SCALE_MIN, _SCALE_MAX))
        use_spectral = bool(rng.integers(0, 2))

        sigma_start = float(rng.uniform(_SIGMA_START_MIN, _SIGMA_START_MAX))
        sigma_end_upper = min(_SIGMA_END_MAX, sigma_start)
        sigma_end = (
            float(rng.uniform(_SIGMA_END_MIN, sigma_end_upper)) if sigma_end_upper > 0 else 0.0
        )

        tv_weight = float(rng.uniform(_TV_MIN, _TV_MAX))
        range_weight = float(rng.uniform(_RANGE_MIN, _RANGE_MAX))

        return cls(
            steer_strength_scale_sae=steer_strength,
            steer_timesteps_mode=steer_mode,
            prior_guidance_scale=prior_guidance,
            prior_num_inference_steps=prior_steps,
            learning_rate=lr,
            num_steps=num_steps,
            jitter_max=jitter,
            rotate_max=rotate,
            scale_max=scale,
            use_gradient_spectral_filtering=use_spectral,
            gradient_smoothing_sigma_start=sigma_start,
            gradient_smoothing_sigma_end=sigma_end,
            total_variation_penalty_weight=tv_weight,
            range_penalty_weight=range_weight,
        )

    @classmethod
    def default_sd14(cls) -> "WholePipelineGenome":
        """Return the SD 1.4 Stage 1 baseline genome (arXiv:2605.08218 defaults)."""
        return cls(
            steer_strength_scale_sae=500.0,
            steer_timesteps_mode="active_timesteps",
            prior_guidance_scale=1.0,
            prior_num_inference_steps=50,
            learning_rate=0.05,
            num_steps=100,
            jitter_max=1,
            rotate_max=5.0,
            scale_max=1.1,
            use_gradient_spectral_filtering=True,
            gradient_smoothing_sigma_start=0.5,
            gradient_smoothing_sigma_end=0.0,
            total_variation_penalty_weight=0.5,
            range_penalty_weight=0.5,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize genome fields into a JSON-compatible dictionary."""
        return {
            "steer_strength_scale_sae": float(self.steer_strength_scale_sae),
            "steer_timesteps_mode": str(self.steer_timesteps_mode),
            "prior_guidance_scale": float(self.prior_guidance_scale),
            "prior_num_inference_steps": int(self.prior_num_inference_steps),
            "learning_rate": float(self.learning_rate),
            "num_steps": int(self.num_steps),
            "jitter_max": int(self.jitter_max),
            "rotate_max": float(self.rotate_max),
            "scale_max": float(self.scale_max),
            "use_gradient_spectral_filtering": bool(self.use_gradient_spectral_filtering),
            "gradient_smoothing_sigma_start": float(self.gradient_smoothing_sigma_start),
            "gradient_smoothing_sigma_end": float(self.gradient_smoothing_sigma_end),
            "total_variation_penalty_weight": float(self.total_variation_penalty_weight),
            "range_penalty_weight": float(self.range_penalty_weight),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WholePipelineGenome":
        """Deserialize a genome from a dictionary produced by `to_dict()`."""
        return cls(
            steer_strength_scale_sae=float(data["steer_strength_scale_sae"]),
            steer_timesteps_mode=data["steer_timesteps_mode"],
            prior_guidance_scale=float(data["prior_guidance_scale"]),
            prior_num_inference_steps=int(data["prior_num_inference_steps"]),
            learning_rate=float(data["learning_rate"]),
            num_steps=int(data["num_steps"]),
            jitter_max=int(data["jitter_max"]),
            rotate_max=float(data["rotate_max"]),
            scale_max=float(data["scale_max"]),
            use_gradient_spectral_filtering=bool(data["use_gradient_spectral_filtering"]),
            gradient_smoothing_sigma_start=float(data["gradient_smoothing_sigma_start"]),
            gradient_smoothing_sigma_end=float(data["gradient_smoothing_sigma_end"]),
            total_variation_penalty_weight=float(data["total_variation_penalty_weight"]),
            range_penalty_weight=float(data["range_penalty_weight"]),
        )

    def estimate_compute_cost(self) -> float:
        """Estimate normalized compute cost across prior ODE steps and DeepDream steps."""
        return float(self.prior_num_inference_steps * 0.5 + self.num_steps)

    def to_stage_overrides(
        self,
        *,
        sae: bool = True,
        max_num_steps: Optional[int] = None,
        max_prior_steps: Optional[int] = None,
    ) -> dict[str, dict[str, Any]]:
        """Translate genome into `PriorStageConfig` and `DeepDreamStageConfig` field overrides.

        Optional `max_prior_steps` and `max_num_steps` cap execution steps for fast dry runs
        without mutating the underlying genome.
        """
        prior_steps = self.prior_num_inference_steps
        if max_prior_steps is not None:
            if max_prior_steps < 1:
                raise ValueError(f"max_prior_steps must be >= 1, got {max_prior_steps}.")
            prior_steps = min(prior_steps, int(max_prior_steps))

        deep_dream_steps = self.num_steps
        if max_num_steps is not None:
            if max_num_steps < 1:
                raise ValueError(f"max_num_steps must be >= 1, got {max_num_steps}.")
            deep_dream_steps = min(deep_dream_steps, int(max_num_steps))

        prior_overrides: dict[str, Any] = {
            "timesteps": self.steer_timesteps_mode,
            "guidance_scale": float(self.prior_guidance_scale),
            "num_inference_steps": int(prior_steps),
        }
        if sae:
            prior_overrides["steer_strength_scale_sae"] = float(self.steer_strength_scale_sae)
        else:
            prior_overrides["steer_strength_scale"] = float(self.steer_strength_scale_sae)

        deep_dream_overrides: dict[str, Any] = {
            "learning_rate": float(self.learning_rate),
            "num_steps": int(deep_dream_steps),
            "jitter_max": int(self.jitter_max),
            "rotate_max": float(self.rotate_max),
            "scale_max": float(self.scale_max),
            "use_gradient_spectral_filtering": bool(self.use_gradient_spectral_filtering),
            "gradient_smoothing_sigma_start": float(self.gradient_smoothing_sigma_start),
            "gradient_smoothing_sigma_end": float(self.gradient_smoothing_sigma_end),
            "total_variation_penalty_weight": float(self.total_variation_penalty_weight),
            "range_penalty_weight": float(self.range_penalty_weight),
        }

        return {
            "prior": prior_overrides,
            "deep_dream": deep_dream_overrides,
        }
