"""Pinned checkpoints for local lecture vision."""

DEFAULT_VISION_MODEL = "35b"
VISION_MODELS = {
    "4b": {"model": "mlx-community/Qwen3.5-4B-4bit",
           "revision": "0e7ffd5c629ef7719d4cbc04069232580bfa9d9c"},
    "9b": {"model": "mlx-community/Qwen3.5-9B-4bit",
           "revision": "8b2b98c00a6b4d291155e4890773ca8f769aee53"},
    "35b": {"model": "unsloth/Qwen4-35B-A3B-MLX-4bit",
            "revision": "ee9d210744422f9c29214c69ad16ac2f13e0b115"},
}
