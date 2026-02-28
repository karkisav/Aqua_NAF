"""
Inference Script for Underwater Image Enhancement

Supports single image, directory, or batch processing with **any** registered
model architecture.  The model name can be auto-detected from checkpoint
metadata or inferred from state-dict key signatures.

Usage:
    # Single image (auto-detect model from checkpoint)
    python inference.py -i image.jpg -c checkpoints/best.pth

    # Directory of images
    python inference.py -i ./input_images -o ./enhanced -c checkpoints/best.pth

    # Explicit model override
    python inference.py -i image.jpg -c best.pth -m water_nafnet

    # Side-by-side comparison strip
    python inference.py -i ./input -o ./compare -c best.pth --side-by-side

    # Benchmark throughput
    python inference.py -c best.pth --benchmark --benchmark-size 512
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm

from uie.models import get_model, _MODEL_REGISTRY

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════════════
# Constants
# ═════════════════════════════════════════════════════════════════════════════

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
PAD_MULTIPLE = 32  # encoder-decoder models need spatial dims divisible by this

#: Unique state-dict key prefixes used to fingerprint each architecture.
#: Order matters — first match wins.
_KEY_SIGNATURES: List[Tuple[str, ...]] = [
    # (key_prefix_required, ...) -> model_name
]
_SIGNATURE_TO_MODEL: Dict[str, str] = {}


def _register_signatures() -> None:
    """Build the signature table once at import time."""
    _sigs = [
        (("encoders.", "middle_blks.", "decoders.", "intro."), "water_nafnet"),
        (("enc1.", "dec3.", "bottleneck.", "color_corr."), "student_unet"),
        (("intro.", "enc1.", "down1.", "dec1."), "factorized"),
    ]
    for prefixes, name in _sigs:
        _KEY_SIGNATURES.append(prefixes)
        _SIGNATURE_TO_MODEL[prefixes] = name


_register_signatures()


# ═════════════════════════════════════════════════════════════════════════════
# Image I/O helpers
# ═════════════════════════════════════════════════════════════════════════════

def collect_image_paths(source: str | Path) -> List[Path]:
    """Return sorted image paths from a file or directory.

    Raises:
        FileNotFoundError: *source* does not exist.
        ValueError:        No supported images found.
    """
    source = Path(source)

    if source.is_file():
        if source.suffix.lower() in SUPPORTED_EXTENSIONS:
            return [source]
        raise ValueError(f"Unsupported file type: {source.suffix}")

    if source.is_dir():
        paths = sorted(
            p
            for p in source.iterdir()
            if p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not paths:
            raise ValueError(f"No images found in {source}")
        return paths

    raise FileNotFoundError(f"Input not found: {source}")


def load_image(
    path: Path, resize: Optional[int] = None,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Load *path* as a ``(1, 3, H, W)`` tensor in ``[0, 1]``.

    Returns:
        tensor:        ``(1, 3, H, W)``
        original_size: ``(H, W)`` before any resize
    """
    img = Image.open(path).convert("RGB")
    original_size: Tuple[int, int] = (img.height, img.width)

    tx: list = [transforms.ToTensor()]
    if resize is not None:
        tx.insert(0, transforms.Resize((resize, resize)))

    return transforms.Compose(tx)(img).unsqueeze(0), original_size


def pad_to_multiple(
    tensor: torch.Tensor, multiple: int = PAD_MULTIPLE,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Reflect-pad so spatial dims are divisible by *multiple*.

    Returns:
        padded tensor, original ``(H, W)`` for later cropping
    """
    _, _, h, w = tensor.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h or pad_w:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")
    return tensor, (h, w)


def save_tensor_as_image(
    tensor: torch.Tensor,
    path: Path,
    original_size: Optional[Tuple[int, int]] = None,
) -> None:
    """Clamp to ``[0, 1]``, optionally resize, and save."""
    tensor = torch.clamp(tensor, 0, 1)
    if original_size is not None:
        h, w = original_size
        if tensor.shape[-2:] != (h, w):
            tensor = F.interpolate(
                tensor, size=(h, w), mode="bilinear", align_corners=False,
            )
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    save_image(tensor, path)


def make_side_by_side(
    inp: torch.Tensor, enhanced: torch.Tensor,
) -> torch.Tensor:
    """Concatenate input and enhanced tensors along the width axis.

    Both tensors must be ``(1, 3, H, W)`` or ``(3, H, W)``.
    """
    if inp.dim() == 3:
        inp = inp.unsqueeze(0)
    if enhanced.dim() == 3:
        enhanced = enhanced.unsqueeze(0)
    return torch.cat([inp, enhanced], dim=-1)


# ═════════════════════════════════════════════════════════════════════════════
# Checkpoint utilities
# ═════════════════════════════════════════════════════════════════════════════

def _extract_state_dict(checkpoint) -> Dict[str, torch.Tensor]:
    """Normalise any checkpoint format into a plain state_dict."""
    if not isinstance(checkpoint, dict):
        return checkpoint  # raw state_dict tensor map

    for key in ("model_state_dict", "state_dict"):
        if key in checkpoint:
            sd = checkpoint[key]
            break
    else:
        sd = checkpoint

    # Strip DDP / DataParallel 'module.' prefix
    first_key = next(iter(sd), "")
    if first_key.startswith("module."):
        sd = {k.removeprefix("module."): v for k, v in sd.items()}

    return sd


def _read_checkpoint_metadata(checkpoint: dict) -> Dict:
    """Extract metadata dict that was saved alongside the weights."""
    meta: Dict = {}
    if not isinstance(checkpoint, dict):
        return meta

    # model_name may be stored directly or inside a nested config
    if "model_name" in checkpoint:
        meta["model_name"] = checkpoint["model_name"]
    elif "config" in checkpoint:
        cfg = checkpoint["config"]
        if isinstance(cfg, dict):
            meta["model_name"] = cfg.get("model", {}).get("name")
            meta["base_channels"] = cfg.get("model", {}).get("base_channels")

    meta["epoch"] = checkpoint.get("epoch")
    meta["metrics"] = checkpoint.get("metrics", {})
    return meta


def detect_model_name(state_dict: Dict[str, torch.Tensor]) -> Optional[str]:
    """Infer model architecture from state-dict key patterns.

    Returns the canonical registry name or ``None`` if unrecognised.
    """
    keys_str = " ".join(state_dict.keys())
    for prefixes, name in zip(_KEY_SIGNATURES, _SIGNATURE_TO_MODEL.values()):
        if all(p in keys_str for p in prefixes):
            return name
    return None


# ═════════════════════════════════════════════════════════════════════════════
# Model loading
# ═════════════════════════════════════════════════════════════════════════════

def load_model(
    checkpoint_path: str,
    model_name: Optional[str] = None,
    base_channels: int = 32,
    device: str = "cuda",
    strict: bool = True,
) -> Tuple[nn.Module, Dict]:
    """Load a model from *checkpoint_path*.

    Resolution order for the architecture name:

    1. Explicit *model_name* argument  (CLI ``--model``)
    2. ``model_name`` field stored **inside** the checkpoint
    3. Auto-detection from state-dict key signatures

    Args:
        checkpoint_path: Path to ``.pth`` file.
        model_name:      Override architecture name (``None`` = auto-detect).
        base_channels:   Passed to the model constructor.
        device:          Target device string.
        strict:          Passed to ``load_state_dict``.

    Returns:
        model: Ready-to-use model in eval mode on *device*.
        meta:  Dict with ``model_name``, ``epoch``, ``metrics``, etc.

    Raises:
        RuntimeError: Architecture cannot be determined or weights mismatch.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = _extract_state_dict(checkpoint)
    meta = _read_checkpoint_metadata(checkpoint)

    # ── Resolve model name ──
    resolved_name = (
        model_name
        or meta.get("model_name")
        or detect_model_name(state_dict)
    )
    if resolved_name is None:
        available = ", ".join(sorted(_MODEL_REGISTRY))
        raise RuntimeError(
            f"Cannot auto-detect model architecture from checkpoint "
            f"'{checkpoint_path}'.  Specify --model explicitly.  "
            f"Available: {available}"
        )

    meta["model_name"] = resolved_name
    logger.info("Resolved model architecture: %s", resolved_name)

    # ── Instantiate & load weights ──
    model = get_model(resolved_name, base_channels=base_channels)
    model.load_state_dict(state_dict, strict=strict)
    model.to(device).eval()

    return model, meta


# ═════════════════════════════════════════════════════════════════════════════
# Inference engine
# ═════════════════════════════════════════════════════════════════════════════

class Enhancer:
    """High-level underwater image enhancement wrapper.

    The model architecture is **auto-detected** from the checkpoint unless
    overridden via *model_name*.

    Usage::

        enhancer = Enhancer("best.pth")                       # auto-detect
        enhancer = Enhancer("best.pth", model_name="water_nafnet")

        # Single tensor
        out = enhancer.enhance(tensor)

        # Single file
        enhancer.enhance_file("in.jpg", "out.jpg")

        # Whole directory
        enhancer.enhance_batch("./in", "./out")
    """

    def __init__(
        self,
        checkpoint: str,
        model_name: Optional[str] = None,
        base_channels: int = 32,
        device: str = "cuda",
    ):
        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.model, self._meta = load_model(
            checkpoint, model_name, base_channels, self.device,
        )
        self.model_name: str = self._meta["model_name"]
        self.num_params = sum(p.numel() for p in self.model.parameters()) / 1e6

        logger.info(
            "Loaded %s (%.2fM params) on %s", self.model_name, self.num_params, self.device,
        )
        if self._meta.get("epoch"):
            logger.info(
                "  Checkpoint epoch %d | best PSNR %.2f",
                self._meta["epoch"],
                self._meta.get("metrics", {}).get("best_psnr", 0),
            )

    # ── Core inference ───────────────────────────────────────────────────

    @torch.no_grad()
    def enhance(
        self,
        image: torch.Tensor,
        pad_multiple: int = PAD_MULTIPLE,
    ) -> torch.Tensor:
        """Enhance a single image tensor.

        Args:
            image: ``(1, 3, H, W)`` or ``(3, H, W)`` in ``[0, 1]``.
            pad_multiple: Pad spatial dims to a multiple of this.

        Returns:
            Enhanced tensor clamped to ``[0, 1]``, original spatial size.
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)

        image = image.to(self.device)
        padded, (h, w) = pad_to_multiple(image, pad_multiple)

        output = self.model(padded)
        output = output[:, :, :h, :w]

        return torch.clamp(output, 0, 1)

    # ── File-level helpers ───────────────────────────────────────────────

    def enhance_file(
        self,
        input_path: str | Path,
        output_path: Optional[str | Path] = None,
        resize: Optional[int] = None,
        side_by_side: bool = False,
    ) -> Path:
        """Enhance a single image file and save the result.

        Args:
            input_path:   Source image.
            output_path:  Destination (auto-generated if ``None``).
            resize:       Resize before processing; restore afterwards.
            side_by_side: Save input|enhanced comparison strip.

        Returns:
            Path to the saved output.
        """
        input_path = Path(input_path)
        if output_path is None:
            suffix = "_compare" if side_by_side else "_enhanced"
            output_path = input_path.parent / f"{input_path.stem}{suffix}{input_path.suffix}"
        output_path = Path(output_path)

        tensor, original_size = load_image(input_path, resize)
        enhanced = self.enhance(tensor)

        restore_size = original_size if resize is not None else None

        if side_by_side:
            # Resize enhanced back to input tensor size for consistent strip
            comparison = make_side_by_side(tensor, enhanced.cpu())
            save_tensor_as_image(comparison, output_path)
        else:
            save_tensor_as_image(enhanced, output_path, restore_size)

        return output_path

    def enhance_batch(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        resize: Optional[int] = None,
        side_by_side: bool = False,
        show_progress: bool = True,
    ) -> List[Path]:
        """Enhance every image in *input_dir* and write to *output_dir*.

        Returns:
            List of saved output paths.
        """
        input_paths = collect_image_paths(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        suffix = "_compare" if side_by_side else "_enhanced"
        output_paths: List[Path] = []
        iterator = tqdm(input_paths, desc="Enhancing") if show_progress else input_paths

        for path in iterator:
            out_path = output_dir / f"{path.stem}{suffix}{path.suffix}"
            self.enhance_file(path, out_path, resize, side_by_side)
            output_paths.append(out_path)

        return output_paths


# ═════════════════════════════════════════════════════════════════════════════
# Benchmarking
# ═════════════════════════════════════════════════════════════════════════════

def benchmark(
    enhancer: Enhancer,
    size: int = 256,
    iterations: int = 100,
    warmup: int = 10,
) -> Dict[str, float]:
    """Time *iterations* forward passes and report FPS / latency.

    Returns:
        Dict with ``fps``, ``ms_per_image``, ``total_seconds``.
    """
    dummy = torch.randn(1, 3, size, size)

    for _ in range(warmup):
        enhancer.enhance(dummy)
    if enhancer.device != "cpu":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iterations):
        enhancer.enhance(dummy)
    if enhancer.device != "cpu":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    fps = iterations / elapsed
    ms = elapsed / iterations * 1000

    logger.info("Benchmark: %dx%d | %d iterations", size, size, iterations)
    logger.info("  Model : %s (%.2fM params)", enhancer.model_name, enhancer.num_params)
    logger.info("  Device: %s", enhancer.device)
    logger.info("  Speed : %.1f FPS  (%.1f ms / image)", fps, ms)

    return {"fps": fps, "ms_per_image": ms, "total_seconds": elapsed}


# ═════════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════════

def _build_parser() -> argparse.ArgumentParser:
    available_models = sorted(_MODEL_REGISTRY)

    parser = argparse.ArgumentParser(
        description="Underwater Image Enhancement — Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Available models: {', '.join(available_models)}

Examples
--------
  # Auto-detect model from checkpoint
  python inference.py -i image.jpg -c checkpoints/best.pth

  # Explicit model
  python inference.py -i ./in -o ./out -c best.pth -m water_nafnet

  # Side-by-side comparison
  python inference.py -i ./in -o ./compare -c best.pth --side-by-side

  # Benchmark
  python inference.py -c best.pth --benchmark --benchmark-size 512
""",
    )

    # ── Required ──
    parser.add_argument(
        "-c", "--checkpoint", required=True,
        help="Path to model checkpoint (.pth)",
    )

    # ── I/O ──
    io_group = parser.add_argument_group("input / output")
    io_group.add_argument(
        "-i", "--input", default=None,
        help="Input image or directory",
    )
    io_group.add_argument(
        "-o", "--output", default=None,
        help="Output file or directory (auto-generated if omitted)",
    )
    io_group.add_argument(
        "--resize", type=int, default=None, metavar="PX",
        help="Resize to PxP before processing (original size restored on save)",
    )
    io_group.add_argument(
        "--side-by-side", action="store_true",
        help="Save input|enhanced comparison strip",
    )

    # ── Model ──
    model_group = parser.add_argument_group("model")
    model_group.add_argument(
        "-m", "--model", default=None, choices=available_models,
        help="Model architecture (default: auto-detect from checkpoint)",
    )
    model_group.add_argument(
        "--base-channels", type=int, default=32, metavar="CH",
        help="Base channel width passed to model constructor (default: 32)",
    )

    # ── Runtime ──
    runtime_group = parser.add_argument_group("runtime")
    runtime_group.add_argument(
        "--device", default="cuda", choices=["cuda", "cpu"],
        help="Compute device (default: cuda)",
    )
    runtime_group.add_argument(
        "--benchmark", action="store_true",
        help="Run throughput benchmark instead of enhancing images",
    )
    runtime_group.add_argument(
        "--benchmark-size", type=int, default=256, metavar="PX",
        help="Spatial resolution for benchmark (default: 256)",
    )
    runtime_group.add_argument(
        "--benchmark-iters", type=int, default=100, metavar="N",
        help="Number of forward passes for benchmark (default: 100)",
    )

    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = _build_parser().parse_args()

    enhancer = Enhancer(
        checkpoint=args.checkpoint,
        model_name=args.model,
        base_channels=args.base_channels,
        device=args.device,
    )

    # ── Benchmark mode ──
    if args.benchmark:
        benchmark(enhancer, size=args.benchmark_size, iterations=args.benchmark_iters)
        return

    # ── Enhancement mode ──
    if args.input is None:
        logger.error("--input is required (unless using --benchmark)")
        return

    input_path = Path(args.input)

    if input_path.is_file():
        result = enhancer.enhance_file(
            input_path,
            args.output,
            resize=args.resize,
            side_by_side=args.side_by_side,
        )
        logger.info("Saved: %s", result)

    elif input_path.is_dir():
        output_dir = args.output or f"{input_path}_enhanced"
        results = enhancer.enhance_batch(
            input_path, output_dir,
            resize=args.resize,
            side_by_side=args.side_by_side,
        )
        logger.info("Enhanced %d images -> %s", len(results), output_dir)

    else:
        raise FileNotFoundError(f"Input not found: {input_path}")


if __name__ == "__main__":
    main()