"""Small-sample generation metrics for one defect class (§4.2)."""

from collections.abc import Callable, Iterable, Iterator
from itertools import combinations, islice, product
from math import comb

import torch
from torch import Tensor


def polynomial_kid(real: Tensor, generated: Tensor) -> float:
    """Unbiased squared MMD with the KID kernel, using all feature vectors."""
    if real.ndim != 2 or generated.ndim != 2 or real.size(1) != generated.size(1):
        raise ValueError("Expected two feature matrices of equal width")
    n, m = len(real), len(generated)
    if min(n, m) < 2:
        raise ValueError("KID requires at least two real and two generated samples")
    x = real.to(device="cpu", dtype=torch.float64)
    y = generated.to(device="cpu", dtype=torch.float64)

    def kernel(a: Tensor, b: Tensor) -> Tensor:
        return (a @ b.T / a.size(1) + 1).pow(3)

    def within(k: Tensor, size: int) -> Tensor:
        return (k.sum() - k.diagonal().sum()) / (size * (size - 1))

    # The unbiased estimate can be negative, particularly for very small sets.
    return float(within(kernel(x, x), n) + within(kernel(y, y), m) - 2 * kernel(x, y).mean())


def _pair_distances(
    left: Tensor,
    right: Tensor,
    pairs: Iterable[tuple[int, int]],
    distance: Callable[[Tensor, Tensor], Tensor],
    batch_size: int,
) -> Iterator[Tensor]:
    indices = iter(pairs)
    while batch := list(islice(indices, batch_size)):
        a, b = zip(*batch)
        yield distance(left[list(a)], right[list(b)]).reshape(-1).cpu()


def clustered_lpips(
    real: Tensor,
    generated: Tensor,
    distance: Callable[[Tensor, Tensor], Tensor],
    batch_size: int = 16,
) -> tuple[float | None, int]:
    """Assign each generated image to its nearest real exemplar in LPIPS.

    Compute the mean distance within each non-singleton cluster and give
    each such cluster equal weight, irrespective of its population.
    """
    if batch_size < 1 or not len(real) or not len(generated):
        raise ValueError("Expected nonempty image sets and a positive batch size")
    pairs = product(range(len(generated)), range(len(real)))
    distances = _pair_distances(generated, real, pairs, distance, batch_size)
    nearest = torch.cat(list(distances)).view(len(generated), len(real)).argmin(1)
    means = []
    for label in nearest.unique():
        members = torch.where(nearest == label)[0].tolist()
        if len(members) < 2:
            continue
        distances = _pair_distances(
            generated, generated, combinations(members, 2), distance, batch_size
        )
        total = sum(float(chunk.double().sum()) for chunk in distances)
        means.append(total / comb(len(members), 2))
    return (sum(means) / len(means) if means else None), len(means)


def _load_metrics(device: torch.device):
    try:
        import lpips
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    except ImportError as error:
        raise ImportError("Generation metrics require torch-fidelity and lpips") from error

    inception = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"])
    perceptual = lpips.LPIPS(net="alex", verbose=False)
    return inception.eval().to(device), perceptual.eval().to(device)


@torch.inference_mode()
def generation_metrics(real: Tensor, generated: Tensor, batch_size: int = 16) -> dict:
    """Evaluate equal-resolution NCHW RGB images in [0, 1]. Report raw KID."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if real.device != generated.device or real.shape[1:] != generated.shape[1:]:
        raise ValueError("Expected matching image shapes and devices")
    for x in (real, generated):
        if x.ndim != 4 or x.size(1) != 3 or len(x) < 2:
            raise ValueError("Each set must contain at least two NCHW RGB images")
        lo, hi = torch.aminmax(x)
        if not (0 <= lo and hi <= 1):
            raise ValueError("Images must be finite and in [0, 1]")

    inception, perceptual = _load_metrics(real.device)

    def features(images: Tensor) -> Tensor:
        return torch.cat(
            [
                inception((batch.float() * 255).round().byte())[0]
                for batch in images.split(batch_size)
            ]
        )

    def distance(a: Tensor, b: Tensor) -> Tensor:
        return perceptual(2 * a.float() - 1, 2 * b.float() - 1)

    kid = polynomial_kid(features(real), features(generated))
    diversity, valid = clustered_lpips(real, generated, distance, batch_size)
    return {
        "kid": kid,
        "clustered_lpips": diversity,
        "valid_clusters": valid,
        "real_count": len(real),
        "generated_count": len(generated),
    }
