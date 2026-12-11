"""Epistasis-aware multi-objective NSGA-II optimizer for whole-pipeline evolutionary tuning."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
import json
import math
import os
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np

from diffusion_deep_dream_research.core.evolution.genome import GENOME_DIM, WholePipelineGenome

CrossoverOperator = Literal["rotated_de", "pcx", "sbx"]
Objectives = tuple[float, float, float]
EvaluateFn = Callable[[WholePipelineGenome, int, int], tuple[Objectives, dict[str, Any]]]

DEFAULT_HYPERVOLUME_REF_POINT: Objectives = (0.0, 350.0, 0.0)


def _to_json_compatible(value: Any) -> Any:
    """Recursively convert numpy/Path values into plain JSON-serializable Python types."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_compatible(v) for v in value]
    return str(value)


@dataclass
class Individual:
    """Single evaluated candidate in the tri-objective NSGA-II population.

    All objectives are minimized: `(-interpretability, compute_cost, -diversity)`.
    """

    genome: WholePipelineGenome
    objectives: Objectives
    generation: int
    individual_id: int
    rank: int = 0
    crowding_distance: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.objectives) != 3:
            raise ValueError(
                f"Expected 3 objectives (-interpretability, compute_cost, -diversity), "
                f"got {len(self.objectives)}."
            )
        self.objectives = (
            float(self.objectives[0]),
            float(self.objectives[1]),
            float(self.objectives[2]),
        )
        self.generation = int(self.generation)
        self.individual_id = int(self.individual_id)
        self.rank = int(self.rank)
        self.crowding_distance = float(self.crowding_distance)
        self.metadata = dict(self.metadata) if self.metadata is not None else {}

    def to_dict(self) -> dict[str, Any]:
        """Serialize individual into a JSON-compatible dictionary."""
        return {
            "genome": self.genome.to_dict(),
            "objectives": [float(v) for v in self.objectives],
            "generation": int(self.generation),
            "individual_id": int(self.individual_id),
            "rank": int(self.rank),
            "crowding_distance": float(self.crowding_distance),
            "metadata": _to_json_compatible(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Individual":
        """Deserialize an individual from a dictionary produced by `to_dict()`."""
        raw_obj = data["objectives"]
        if len(raw_obj) != 3:
            raise ValueError(f"Expected 3 objectives, got {len(raw_obj)}.")
        raw_cd = data.get("crowding_distance", 0.0)
        cd = float("inf") if raw_cd is None else float(raw_cd)
        return cls(
            genome=WholePipelineGenome.from_dict(data["genome"]),
            objectives=(float(raw_obj[0]), float(raw_obj[1]), float(raw_obj[2])),
            generation=int(data["generation"]),
            individual_id=int(data["individual_id"]),
            rank=int(data.get("rank", 0)),
            crowding_distance=cd,
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class NSGA2Config:
    """Configuration for epistasis-aware NSGA-II evolutionary optimization."""

    population_size: int = 16
    num_generations: int = 15
    seed: int = 42
    crossover_operator: CrossoverOperator = "rotated_de"
    crossover_rate: float = 0.9
    de_scale: float = 0.5
    mutation_prob: Optional[float] = None
    mutation_eta: float = 20.0
    include_default_seed: bool = True

    def __post_init__(self) -> None:
        self.population_size = int(self.population_size)
        self.num_generations = int(self.num_generations)
        self.seed = int(self.seed)
        self.crossover_rate = float(self.crossover_rate)
        self.de_scale = float(self.de_scale)
        self.mutation_eta = float(self.mutation_eta)
        self.include_default_seed = bool(self.include_default_seed)
        if self.mutation_prob is not None:
            self.mutation_prob = float(self.mutation_prob)

        if self.population_size < 1:
            raise ValueError(f"population_size must be >= 1, got {self.population_size}.")
        if self.num_generations < 1:
            raise ValueError(f"num_generations must be >= 1, got {self.num_generations}.")
        if self.crossover_operator not in ("rotated_de", "pcx", "sbx"):
            raise ValueError(
                f"Invalid crossover_operator={self.crossover_operator!r}; "
                "expected one of ('rotated_de', 'pcx', 'sbx')."
            )
        if not (0.0 <= self.crossover_rate <= 1.0):
            raise ValueError(f"crossover_rate must be in [0.0, 1.0], got {self.crossover_rate}.")
        if self.de_scale <= 0.0:
            raise ValueError(f"de_scale must be > 0.0, got {self.de_scale}.")
        if self.mutation_eta < 0.0:
            raise ValueError(f"mutation_eta must be >= 0.0, got {self.mutation_eta}.")
        if self.mutation_prob is not None and not (0.0 <= self.mutation_prob <= 1.0):
            raise ValueError(f"mutation_prob must be in [0.0, 1.0], got {self.mutation_prob}.")


@dataclass
class EvolutionRunResult:
    """Complete output of an NSGA-II evolutionary campaign."""

    final_population: list[Individual]
    pareto_front: list[Individual]
    knee_point: Individual
    history: list[Individual]
    hypervolume_by_generation: list[float]
    total_evaluations: int


def fast_non_dominated_sort(objectives: np.ndarray) -> list[list[int]]:
    """Partition an `(N, M)` minimization objective matrix into Pareto dominance fronts."""
    obj = np.asarray(objectives, dtype=np.float64)
    if obj.ndim != 2:
        raise ValueError(f"objectives must be 2D (N, M), got shape {obj.shape}.")
    n = obj.shape[0]
    if n == 0:
        return []

    # Any row containing NaN is treated as (+inf, ..., +inf) so all finite solutions dominate it.
    nan_rows = np.any(np.isnan(obj), axis=1)
    if np.any(nan_rows):
        obj = obj.copy()
        obj[nan_rows] = np.inf

    domination_count = np.zeros(n, dtype=np.int64)
    dominated_sets: list[list[int]] = [[] for _ in range(n)]

    for p in range(n):
        le = np.all(obj[p] <= obj, axis=1)
        lt = np.any(obj[p] < obj, axis=1)
        dom_idx = np.flatnonzero(le & lt)
        dominated_sets[p] = dom_idx.tolist()
        domination_count[dom_idx] += 1

    fronts: list[list[int]] = []
    current_front = np.flatnonzero(domination_count == 0).tolist()
    while current_front:
        fronts.append(current_front)
        next_front: list[int] = []
        for p in current_front:
            for q in dominated_sets[p]:
                domination_count[q] -= 1
                if domination_count[q] == 0:
                    next_front.append(q)
        current_front = next_front

    return fronts


def assign_crowding_distance(objectives: np.ndarray, front: list[int]) -> np.ndarray:
    """Compute NSGA-II crowding distances for indices in `front` (aligned with `front` order)."""
    obj = np.asarray(objectives, dtype=np.float64)
    if obj.ndim != 2:
        raise ValueError(f"objectives must be 2D (N, M), got shape {obj.shape}.")
    k = len(front)
    if k == 0:
        return np.empty(0, dtype=np.float64)
    if k <= 2:
        return np.full(k, np.inf, dtype=np.float64)

    front_obj = obj[front]
    distances = np.zeros(k, dtype=np.float64)
    num_obj = front_obj.shape[1]

    for m in range(num_obj):
        order = np.argsort(front_obj[:, m], kind="mergesort")
        distances[order[0]] = np.inf
        distances[order[-1]] = np.inf

        f_min = front_obj[order[0], m]
        f_max = front_obj[order[-1], m]
        span = f_max - f_min
        if not np.isfinite(span) or span <= 0.0:
            continue

        for pos in range(1, k - 1):
            idx = order[pos]
            if np.isfinite(distances[idx]):
                neighbor_gap = front_obj[order[pos + 1], m] - front_obj[order[pos - 1], m]
                distances[idx] += neighbor_gap / span

    return distances


def _dominated_area_2d(points_xy: np.ndarray, ref_x: float, ref_y: float) -> float:
    """Exact 2D hypervolume area dominated by `points_xy` with respect to `(ref_x, ref_y)`."""
    if points_xy.shape[0] == 0:
        return 0.0
    order = np.lexsort((points_xy[:, 1], points_xy[:, 0]))
    sorted_xy = points_xy[order]

    area = 0.0
    y_bound = ref_y
    for x, y in sorted_xy:
        if y < y_bound:
            area += (ref_x - float(x)) * (y_bound - float(y))
            y_bound = float(y)
    return area


def compute_hypervolume_3d(
    pareto_objectives: np.ndarray,
    ref_point: tuple[float, float, float] = DEFAULT_HYPERVOLUME_REF_POINT,
) -> float:
    """Compute exact 3D dominated hypervolume (minimization) via Z-dimension sweep."""
    arr = np.asarray(pareto_objectives, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"pareto_objectives must have shape (N, 3), got {arr.shape}.")

    ref = np.asarray(ref_point, dtype=np.float64)
    if ref.shape != (3,) or not np.all(np.isfinite(ref)):
        raise ValueError(f"ref_point must contain 3 finite floats, got {ref_point}.")

    valid_mask = np.all(np.isfinite(arr), axis=1) & np.all(arr < ref[None, :], axis=1)
    pts = arr[valid_mask]
    if pts.shape[0] == 0:
        return 0.0

    # Sweep ascending along objective 2 (z), integrating 2D (x, y) cross-sectional area.
    z_order = np.argsort(pts[:, 2], kind="mergesort")
    pts = pts[z_order]
    n_pts = pts.shape[0]

    volume = 0.0
    for i in range(n_pts):
        z_curr = float(pts[i, 2])
        z_next = float(pts[i + 1, 2]) if (i + 1) < n_pts else float(ref[2])
        dz = z_next - z_curr
        if dz <= 0.0:
            continue
        area = _dominated_area_2d(pts[: i + 1, :2], float(ref[0]), float(ref[1]))
        volume += area * dz

    return float(volume)


def rotated_de_crossover(
    population_vectors: np.ndarray,
    front1_indices: Sequence[int],
    parent_idx: int,
    rng: np.random.Generator,
    scale: float = 0.5,
    cr: float = 0.9,
) -> np.ndarray:
    """DE/current-to-pbest with eigenvector-rotated binomial crossover along Front-1 covariance.

    Computes the eigendecomposition of the Front-1 covariance matrix `C_F1 = V Lambda V^T` and
    applies binomial crossover in the rotated eigenbasis:
        `u = x_i + V D V^T (F * (x_pbest - x_i) + F * (x_r1 - x_r2))`
    Falls back cleanly to standard axis-aligned DE (`V = I`) when `len(front1_indices) < 3` or
    when the Front-1 covariance is degenerate.
    """
    pop = np.asarray(population_vectors, dtype=np.float64)
    if pop.ndim != 2 or pop.shape[0] == 0 or pop.shape[1] == 0:
        raise ValueError(f"population_vectors must be non-empty 2D (N, D), got {pop.shape}.")
    n_pop, dim = pop.shape
    if not (0 <= parent_idx < n_pop):
        raise ValueError(f"parent_idx={parent_idx} out of bounds for population size {n_pop}.")

    x_i = pop[parent_idx]
    if n_pop == 1:
        return np.clip(x_i.copy(), 0.0, 1.0)

    valid_f1 = [int(idx) for idx in front1_indices if 0 <= int(idx) < n_pop]
    if not valid_f1:
        valid_f1 = list(range(n_pop))

    pbest_candidates = [idx for idx in valid_f1 if idx != parent_idx]
    if pbest_candidates:
        pbest_idx = pbest_candidates[int(rng.integers(0, len(pbest_candidates)))]
    else:
        pbest_idx = valid_f1[int(rng.integers(0, len(valid_f1)))]

    other_indices = [idx for idx in range(n_pop) if idx != parent_idx]
    if len(other_indices) >= 2:
        chosen = rng.choice(other_indices, size=2, replace=False)
        r1_idx, r2_idx = int(chosen[0]), int(chosen[1])
    else:
        r1_idx = other_indices[0]
        r2_idx = parent_idx

    delta = scale * (pop[pbest_idx] - x_i) + scale * (pop[r1_idx] - pop[r2_idx])

    # Binomial crossover mask in the working coordinate system (at least one axis mutated).
    mask = rng.random(dim) < cr
    mask[int(rng.integers(0, dim))] = True

    basis: Optional[np.ndarray] = None
    if len(valid_f1) >= 3:
        f1_vecs = pop[valid_f1]
        centered = f1_vecs - f1_vecs.mean(axis=0, keepdims=True)
        cov = (centered.T @ centered) / float(len(valid_f1))
        cov = 0.5 * (cov + cov.T)
        if np.all(np.isfinite(cov)) and float(np.trace(cov)) > 1e-12:
            try:
                _, eigvecs = np.linalg.eigh(cov)
                if np.all(np.isfinite(eigvecs)):
                    basis = eigvecs
            except np.linalg.LinAlgError:
                basis = None

    if basis is not None:
        delta_rot = basis.T @ delta
        masked_rot = np.where(mask, delta_rot, 0.0)
        trial = x_i + basis @ masked_rot
    else:
        trial = x_i + np.where(mask, delta, 0.0)

    return np.clip(trial, 0.0, 1.0)


def pcx_crossover(
    parents: np.ndarray,
    rng: np.random.Generator,
    sigma_zeta: float = 0.1,
    sigma_eta: float = 0.1,
) -> np.ndarray:
    """Parent-Centric Crossover (PCX; Deb et al. 2002) preserving epistatic correlation axes."""
    pts = np.asarray(parents, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] == 0:
        raise ValueError(f"parents must be non-empty 2D (k, D), got {pts.shape}.")

    k, dim = pts.shape
    if k == 1:
        return np.clip(pts[0].copy(), 0.0, 1.0)

    centroid = pts.mean(axis=0)
    anchor_idx = int(rng.integers(0, k))
    x_p = pts[anchor_idx]
    direction = x_p - centroid
    dir_norm = float(np.linalg.norm(direction))

    if dir_norm < 1e-12:
        offsets = pts - centroid[None, :]
        norms = np.linalg.norm(offsets, axis=1)
        best_idx = int(np.argmax(norms))
        dir_norm = float(norms[best_idx])
        if dir_norm < 1e-12:
            return np.clip(x_p.copy(), 0.0, 1.0)
        direction = offsets[best_idx]

    d_hat = direction / dir_norm
    perp_dists: list[float] = []
    for i in range(k):
        if i == anchor_idx:
            continue
        diff = pts[i] - centroid
        perp = diff - float(np.dot(diff, d_hat)) * d_hat
        perp_dists.append(float(np.linalg.norm(perp)))
    mean_perp = float(np.mean(perp_dists)) if perp_dists else 0.0

    w_zeta = float(rng.normal(0.0, sigma_zeta))
    z_iso = rng.normal(0.0, sigma_eta, size=dim)
    # Projection onto d_hat^perp is identical in distribution to sum_{j=1}^{D-1} w_{eta,j} e_j.
    perp_step = z_iso - float(np.dot(z_iso, d_hat)) * d_hat
    offspring = x_p + w_zeta * direction + mean_perp * perp_step
    return np.clip(offspring, 0.0, 1.0)


def sbx_crossover(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    rng: np.random.Generator,
    eta_c: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulated Binary Crossover (SBX) on unit hypercube `[0.0, 1.0]^D`."""
    p1 = np.clip(np.asarray(parent_a, dtype=np.float64), 0.0, 1.0)
    p2 = np.clip(np.asarray(parent_b, dtype=np.float64), 0.0, 1.0)
    if p1.ndim != 1 or p1.shape != p2.shape:
        raise ValueError(
            f"parent_a and parent_b must be 1D with matching shape, got {p1.shape} vs {p2.shape}."
        )

    dim = p1.shape[0]
    u = np.clip(rng.random(dim), 1e-12, 1.0 - 1e-12)
    exponent = 1.0 / (eta_c + 1.0)
    beta = np.where(u <= 0.5, (2.0 * u) ** exponent, (1.0 / (2.0 * (1.0 - u))) ** exponent)

    c1 = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
    c2 = 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2)

    swap = rng.random(dim) < 0.5
    child_a = np.where(swap, c2, c1)
    child_b = np.where(swap, c1, c2)

    return np.clip(child_a, 0.0, 1.0), np.clip(child_b, 0.0, 1.0)


def polynomial_mutation(
    vector: np.ndarray,
    rng: np.random.Generator,
    eta_m: float = 20.0,
    prob: float = 1.0 / GENOME_DIM,
) -> np.ndarray:
    """Bounded Polynomial Mutation (Deb & Goyal 1996) on `[0.0, 1.0]^D`."""
    x = np.clip(np.asarray(vector, dtype=np.float64).copy(), 0.0, 1.0)
    if x.ndim != 1:
        raise ValueError(f"vector must be 1D, got shape {x.shape}.")

    dim = x.shape[0]
    mutate_mask = rng.random(dim) < prob
    if not np.any(mutate_mask):
        return x

    mut_pow = 1.0 / (eta_m + 1.0)
    for i in np.flatnonzero(mutate_mask):
        y = float(x[i])
        delta1 = y
        delta2 = 1.0 - y
        u = float(rng.random())
        if u < 0.5:
            xy = 1.0 - delta1
            val = 2.0 * u + (1.0 - 2.0 * u) * (xy ** (eta_m + 1.0))
            delta_q = (val ** mut_pow) - 1.0
        else:
            xy = 1.0 - delta2
            val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (xy ** (eta_m + 1.0))
            delta_q = 1.0 - (val ** mut_pow)
        x[i] = min(max(y + delta_q, 0.0), 1.0)

    return x


def select_knee_point(pareto_front: Sequence[Individual]) -> Individual:
    """Select the balanced knee solution closest to the min-max normalized utopia point."""
    if not pareto_front:
        raise ValueError("Cannot select knee point from an empty Pareto front.")
    if len(pareto_front) == 1:
        return pareto_front[0]

    obj = np.array([ind.objectives for ind in pareto_front], dtype=np.float64)
    finite_rows = np.all(np.isfinite(obj), axis=1)
    if not np.any(finite_rows):
        return pareto_front[0]

    finite_obj = obj[finite_rows]
    f_min = np.min(finite_obj, axis=0)
    f_max = np.max(finite_obj, axis=0)
    span = f_max - f_min

    norm = np.full_like(obj, np.inf)
    norm[finite_rows] = 0.0
    for m in range(obj.shape[1]):
        if np.isfinite(span[m]) and span[m] > 1e-12:
            norm[finite_rows, m] = (obj[finite_rows, m] - f_min[m]) / span[m]

    dists = np.linalg.norm(norm, axis=1)
    best_idx = min(
        range(len(pareto_front)),
        key=lambda i: (
            round(float(dists[i]), 12) if np.isfinite(dists[i]) else float("inf"),
            float(obj[i, 0]) if np.isfinite(obj[i, 0]) else float("inf"),
            float(obj[i, 1]) if np.isfinite(obj[i, 1]) else float("inf"),
            float(obj[i, 2]) if np.isfinite(obj[i, 2]) else float("inf"),
        ),
    )
    return pareto_front[best_idx]


def _append_history_record(history_path: Path, individual: Individual) -> None:
    """Atomically append one evaluated individual record to JSONL with flush + fsync."""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    record = json.dumps(individual.to_dict(), sort_keys=True) + "\n"
    with open(history_path, "a", encoding="utf-8") as fh:
        fh.write(record)
        fh.flush()
        os.fsync(fh.fileno())


def _load_history_records(history_path: Path) -> list[Individual]:
    """Load existing JSONL history records, tolerating an incomplete trailing line from crashes."""
    if not history_path.exists():
        return []

    raw_lines = history_path.read_text(encoding="utf-8").splitlines()
    individuals: list[Individual] = []
    valid_lines: list[str] = []
    truncated_tail = False

    for idx, raw_line in enumerate(raw_lines):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
            individuals.append(Individual.from_dict(payload))
            valid_lines.append(stripped)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            if idx == len(raw_lines) - 1:
                truncated_tail = True
                break
            raise

    if truncated_tail:
        content = ("\n".join(valid_lines) + "\n") if valid_lines else ""
        with open(history_path, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())

    return individuals


def _crowded_compare_better(a: Individual, b: Individual) -> bool:
    """Return True if `a` strictly dominates `b` under NSGA-II crowded comparison."""
    if a.rank != b.rank:
        return a.rank < b.rank
    if math.isinf(a.crowding_distance) and math.isinf(b.crowding_distance):
        return False
    return a.crowding_distance > b.crowding_distance


def _binary_tournament(population: Sequence[Individual], rng: np.random.Generator) -> int:
    """Select one parent index from `population` via binary tournament on `(rank, crowding)`."""
    n = len(population)
    if n == 1:
        return 0
    pair = rng.choice(n, size=2, replace=False)
    i, j = int(pair[0]), int(pair[1])
    if _crowded_compare_better(population[i], population[j]):
        return i
    if _crowded_compare_better(population[j], population[i]):
        return j
    return i if rng.random() < 0.5 else j


def _rank_population(individuals: Sequence[Individual]) -> list[Individual]:
    """Assign Pareto rank and crowding distance to every individual in `individuals`."""
    if not individuals:
        return []
    obj = np.array([ind.objectives for ind in individuals], dtype=np.float64)
    fronts = fast_non_dominated_sort(obj)
    ranked: list[Optional[Individual]] = [None] * len(individuals)
    for front_rank, front in enumerate(fronts):
        dists = assign_crowding_distance(obj, front)
        for idx, dist in zip(front, dists):
            ranked[idx] = replace(individuals[idx], rank=front_rank, crowding_distance=float(dist))
    return [ind for ind in ranked if ind is not None]


def _select_survivors(combined: Sequence[Individual], pop_size: int) -> list[Individual]:
    """Elitist NSGA-II `(mu + mu)` survivor selection by rank and crowding distance."""
    if not combined:
        return []
    obj = np.array([ind.objectives for ind in combined], dtype=np.float64)
    fronts = fast_non_dominated_sort(obj)
    survivors: list[Individual] = []

    for front_rank, front in enumerate(fronts):
        dists = assign_crowding_distance(obj, front)
        ranked_front = [
            replace(combined[idx], rank=front_rank, crowding_distance=float(dist))
            for idx, dist in zip(front, dists)
        ]
        if len(survivors) + len(ranked_front) <= pop_size:
            survivors.extend(ranked_front)
        else:
            needed = pop_size - len(survivors)
            ranked_front.sort(key=lambda ind: (-ind.crowding_distance, ind.individual_id))
            survivors.extend(ranked_front[:needed])
            break

    return survivors


def _front1_hypervolume(
    population: Sequence[Individual],
    ref_point: Objectives = DEFAULT_HYPERVOLUME_REF_POINT,
) -> float:
    """Compute 3D hypervolume of Front-1 individuals in `population`."""
    front1_objs = [ind.objectives for ind in population if ind.rank == 0]
    if not front1_objs:
        return 0.0
    return compute_hypervolume_3d(np.array(front1_objs, dtype=np.float64), ref_point=ref_point)


class NSGA2Optimizer:
    """Multi-objective NSGA-II optimizer with epistasis-aware crossover and atomic JSONL resume."""

    def __init__(self, config: NSGA2Config) -> None:
        self.config = config
        self.mutation_prob: float = (
            (1.0 / GENOME_DIM) if config.mutation_prob is None else float(config.mutation_prob)
        )

    def _make_initial_genomes(self, rng: np.random.Generator) -> list[WholePipelineGenome]:
        genomes: list[WholePipelineGenome] = []
        if self.config.include_default_seed:
            genomes.append(WholePipelineGenome.default_sd14())
        while len(genomes) < self.config.population_size:
            genomes.append(WholePipelineGenome.sample_random(rng))
        return genomes

    def _make_offspring_genomes(
        self,
        population: Sequence[Individual],
        rng: np.random.Generator,
    ) -> list[WholePipelineGenome]:
        pop_size = self.config.population_size
        pop_vectors = np.array([ind.genome.to_vector() for ind in population], dtype=np.float64)
        front1_indices = [idx for idx, ind in enumerate(population) if ind.rank == 0]
        offspring: list[WholePipelineGenome] = []

        if self.config.crossover_operator == "rotated_de":
            for _ in range(pop_size):
                parent_idx = _binary_tournament(population, rng)
                vec = rotated_de_crossover(
                    pop_vectors,
                    front1_indices,
                    parent_idx,
                    rng,
                    scale=self.config.de_scale,
                    cr=self.config.crossover_rate,
                )
                vec = polynomial_mutation(
                    vec,
                    rng,
                    eta_m=self.config.mutation_eta,
                    prob=self.mutation_prob,
                )
                offspring.append(WholePipelineGenome.from_vector(vec))

        elif self.config.crossover_operator == "pcx":
            num_parents = min(3, len(population))
            for _ in range(pop_size):
                selected: list[int] = []
                while len(selected) < num_parents:
                    cand = _binary_tournament(population, rng)
                    if cand not in selected or len(selected) >= len(population):
                        selected.append(cand)
                    elif len(population) > len(selected):
                        remaining = [i for i in range(len(population)) if i not in selected]
                        selected.append(remaining[int(rng.integers(0, len(remaining)))])
                if rng.random() < self.config.crossover_rate:
                    vec = pcx_crossover(pop_vectors[selected], rng)
                else:
                    vec = pop_vectors[selected[0]].copy()
                vec = polynomial_mutation(
                    vec,
                    rng,
                    eta_m=self.config.mutation_eta,
                    prob=self.mutation_prob,
                )
                offspring.append(WholePipelineGenome.from_vector(vec))

        elif self.config.crossover_operator == "sbx":
            while len(offspring) < pop_size:
                idx_a = _binary_tournament(population, rng)
                idx_b = _binary_tournament(population, rng)
                if rng.random() < self.config.crossover_rate:
                    c1, c2 = sbx_crossover(pop_vectors[idx_a], pop_vectors[idx_b], rng)
                else:
                    c1, c2 = pop_vectors[idx_a].copy(), pop_vectors[idx_b].copy()
                for child_vec in (c1, c2):
                    if len(offspring) >= pop_size:
                        break
                    mutated = polynomial_mutation(
                        child_vec,
                        rng,
                        eta_m=self.config.mutation_eta,
                        prob=self.mutation_prob,
                    )
                    offspring.append(WholePipelineGenome.from_vector(mutated))

        return offspring

    def run(
        self,
        evaluate_fn: EvaluateFn,
        *,
        history_path: Optional[Path] = None,
        resume: bool = True,
        ref_point: Objectives = DEFAULT_HYPERVOLUME_REF_POINT,
    ) -> EvolutionRunResult:
        """Execute multi-objective NSGA-II with optional atomic JSONL checkpointing & resume."""
        resolved_history_path = Path(history_path) if history_path is not None else None
        history: list[Individual] = []

        if resolved_history_path is not None:
            if resume and resolved_history_path.exists():
                history = _load_history_records(resolved_history_path)
            elif not resume and resolved_history_path.exists():
                resolved_history_path.unlink()

        by_generation: dict[int, list[Individual]] = {}
        for ind in history:
            by_generation.setdefault(ind.generation, []).append(ind)
        for gen_inds in by_generation.values():
            gen_inds.sort(key=lambda ind: ind.individual_id)

        next_individual_id = max((ind.individual_id for ind in history), default=-1) + 1
        gen_seeds = np.random.SeedSequence(self.config.seed).spawn(self.config.num_generations)

        population: list[Individual] = []
        hypervolume_by_generation: list[float] = []
        pop_size = self.config.population_size

        for gen in range(self.config.num_generations):
            gen_rng = np.random.default_rng(gen_seeds[gen])
            existing_gen = list(by_generation.get(gen, []))

            if len(existing_gen) >= pop_size:
                gen_evaluated = existing_gen[:pop_size]
            else:
                if gen == 0:
                    candidates = self._make_initial_genomes(gen_rng)
                else:
                    candidates = self._make_offspring_genomes(population, gen_rng)

                gen_evaluated = list(existing_gen)
                for genome in candidates[len(existing_gen) :]:
                    ind_id = next_individual_id
                    next_individual_id += 1
                    objectives, metadata = evaluate_fn(genome, gen, ind_id)
                    individual = Individual(
                        genome=genome,
                        objectives=objectives,
                        generation=gen,
                        individual_id=ind_id,
                        rank=0,
                        crowding_distance=0.0,
                        metadata=metadata,
                    )
                    history.append(individual)
                    gen_evaluated.append(individual)
                    if resolved_history_path is not None:
                        _append_history_record(resolved_history_path, individual)

            if gen == 0:
                population = _rank_population(gen_evaluated)
            else:
                population = _select_survivors([*population, *gen_evaluated], pop_size)

            hypervolume_by_generation.append(_front1_hypervolume(population, ref_point=ref_point))

        pareto_front = [ind for ind in population if ind.rank == 0]
        pareto_front.sort(
            key=lambda ind: (
                ind.objectives[0],
                ind.objectives[1],
                ind.objectives[2],
                ind.individual_id,
            )
        )
        knee_point = select_knee_point(pareto_front)

        return EvolutionRunResult(
            final_population=population,
            pareto_front=pareto_front,
            knee_point=knee_point,
            history=history,
            hypervolume_by_generation=hypervolume_by_generation,
            total_evaluations=len(history),
        )
