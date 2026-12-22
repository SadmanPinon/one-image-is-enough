"""Paths, constants and adapter I/O shared by the animator scripts.

A subject adapter is a safetensors file with the 800 LoRA tensors (rank 128) of the
UniAnimate-DiT transformer: ``blocks.<i>.<self_attn|cross_attn>.<q|k|v|o>.lora_<A|B>.weight``
and ``blocks.<i>.ffn.<0|2>.lora_<A|B>.weight`` for the 40 blocks. It holds the full LoRA
(the UniAnimate pose LoRA it was initialised from plus the subject update), so it replaces
the UniAnimate LoRA rather than adding to it. The pose encoders (``dwpose_embedding``,
``randomref_embedding_pose``) stay frozen during adaptation and are always read from the
UniAnimate checkpoint.
"""

import re
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

WAN_DIR = "Wan2.1-I2V-14B-720P"
UNIANIMATE_LORA = "UniAnimate-DiT/UniAnimate-Wan2.1-14B-Lora-12000.ckpt"

PROMPT = "a person is dancing"
HEIGHT = 832
WIDTH = 480

LORA_RANK = 128
LORA_TARGETS = "q,k,v,o,ffn.0,ffn.2"
NUM_LORA_TENSORS = 800  # 40 blocks x 10 linear layers x (A, B)

POSE_MODULES = ("dwpose_embedding", "randomref_embedding_pose")
ADAPTER_KEY = re.compile(
    r"blocks\.\d+\.((self_attn|cross_attn)\.[qkvo]|ffn\.[02])\.lora_[AB]\.weight"
)


def wan_paths(root):
    """Return the paths of the Wan2.1 and UniAnimate-DiT weights under the weights root.

    Args:
        root: Weights root (see ``oiie.paths.weights_dir``).

    Returns:
        Dict with ``dit`` (list of the 7 DiT shards), ``t5``, ``vae``, ``clip`` and
        ``unianimate_lora``, all as strings.
    """
    wan = Path(root) / WAN_DIR
    paths = {
        "dit": [str(wan / f"diffusion_pytorch_model-0000{i}-of-00007.safetensors") for i in range(1, 8)],
        "t5": str(wan / "models_t5_umt5-xxl-enc-bf16.pth"),
        "vae": str(wan / "Wan2.1_VAE.pth"),
        "clip": str(wan / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"),
        "unianimate_lora": str(Path(root) / UNIANIMATE_LORA),
    }
    missing = [p for p in paths["dit"] + [paths[k] for k in ("t5", "vae", "clip", "unianimate_lora")]
               if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError("Missing weight files:\n  " + "\n  ".join(missing))
    return paths


def load_unianimate(path):
    """Load the UniAnimate-DiT checkpoint.

    Args:
        path: Path of ``UniAnimate-Wan2.1-14B-Lora-12000.ckpt``.

    Returns:
        Tuple ``(lora, pose)``. ``lora`` maps PEFT parameter names of the transformer
        (``blocks.0.self_attn.q.lora_A.default.weight``, ...) to tensors. ``pose`` holds the
        pose-encoder tensors under their original names (``dwpose_embedding.0.weight``, ...).
    """
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    lora = {k.split("pipe.dit.")[1]: v for k, v in state_dict.items() if "pipe.dit." in k}
    pose = {k: v for k, v in state_dict.items() if k.startswith(POSE_MODULES)}
    return lora, pose


def adapter_key(name):
    """Convert a PEFT parameter name to the adapter key format (drops the adapter name).

    Args:
        name: For example ``blocks.0.self_attn.q.lora_A.default.weight``.

    Returns:
        For example ``blocks.0.self_attn.q.lora_A.weight``.
    """
    return name.replace(".lora_A.default.", ".lora_A.").replace(".lora_B.default.", ".lora_B.")


def save_adapter(lora, path):
    """Write a subject adapter.

    Args:
        lora: Mapping from adapter keys to LoRA tensors (any float dtype, any device).
        path: Output ``.safetensors`` path.

    Raises:
        ValueError: If the keys are not exactly the 800 expected LoRA tensors.
    """
    bad = [k for k in lora if not ADAPTER_KEY.fullmatch(k)]
    if bad or len(lora) != NUM_LORA_TENSORS:
        raise ValueError(f"Expected {NUM_LORA_TENSORS} LoRA tensors, got {len(lora)}; "
                         f"unexpected keys: {bad[:5]}")
    tensors = {k: v.detach().to("cpu", torch.bfloat16).contiguous() for k, v in sorted(lora.items())}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path))


def load_adapter(path):
    """Read a subject adapter written by ``save_adapter``.

    Args:
        path: Path of the ``.safetensors`` file.

    Returns:
        Mapping from adapter keys to bf16 tensors.
    """
    lora = load_file(str(path))
    bad = [k for k in lora if not ADAPTER_KEY.fullmatch(k)]
    if bad or len(lora) != NUM_LORA_TENSORS:
        raise ValueError(f"{path} is not a subject adapter: {len(lora)} tensors, "
                         f"unexpected keys: {bad[:5]}")
    return lora


def read_keyposes(path):
    """Read key-pose frame indices.

    Args:
        path: Text file with integer frame indices separated by commas, spaces or
            newlines, the reference frame first.

    Returns:
        List of indices in file order.
    """
    text = Path(path).read_text()
    indices = [int(tok) for tok in re.split(r"[,\s]+", text.strip()) if tok]
    if not indices:
        raise ValueError(f"No frame indices in {path}")
    return indices
