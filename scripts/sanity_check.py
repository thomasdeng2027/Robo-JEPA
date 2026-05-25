#!/usr/bin/env python3
"""
sanity_check.py — verify the environment before running anything.

Usage:
    python scripts/sanity_check.py
"""
import sys
import importlib
from pathlib import Path

PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"
WARN = "\033[93m[WARN]\033[0m"

def check(label: str, fn):
    try:
        result = fn()
        print(f"{PASS} {label}" + (f": {result}" if result else ""))
        return True
    except Exception as e:
        print(f"{FAIL} {label}: {e}")
        return False


def main():
    all_ok = True

    print("=" * 60)
    print("Robo-JEPA Sanity Check")
    print("=" * 60)

    # ── Python version ────────────────────────────────────────────────────────
    ver = sys.version_info
    ok = check("Python version", lambda: f"{ver.major}.{ver.minor}.{ver.micro}")
    if ver.major < 3 or ver.minor < 9:
        print(f"  {WARN} Python 3.10+ recommended")
    all_ok &= ok

    # ── PyTorch ───────────────────────────────────────────────────────────────
    def check_torch():
        import torch
        return f"torch {torch.__version__}"
    all_ok &= check("torch import", check_torch)

    def check_cuda():
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        n = torch.cuda.device_count()
        names = [torch.cuda.get_device_name(i) for i in range(n)]
        return f"{n} GPU(s): {names}"
    all_ok &= check("CUDA available", check_cuda)

    def check_cuda_version():
        import torch
        return torch.version.cuda
    check("CUDA version (torch)", check_cuda_version)

    def check_torchvision():
        import torchvision
        return torchvision.__version__
    all_ok &= check("torchvision", check_torchvision)

    # ── Core packages ─────────────────────────────────────────────────────────
    for pkg in ["einops", "h5py", "numpy", "scipy", "imageio", "cv2", "tqdm",
                "matplotlib", "omegaconf", "hydra", "loguru", "wandb", "timm"]:
        all_ok &= check(f"import {pkg}", lambda p=pkg: importlib.import_module(p).__version__)

    # ── LIBERO ────────────────────────────────────────────────────────────────
    def check_libero():
        import libero
        from libero.libero import benchmark
        bd = benchmark.get_benchmark_dict()
        return f"suites: {list(bd.keys())}"
    ok = check("LIBERO import + benchmark", check_libero)
    if not ok:
        print(f"  {WARN} Install LIBERO: bash scripts/setup_env.sh")
    all_ok &= ok

    # ── C-JEPA predictor ──────────────────────────────────────────────────────
    def check_cjepa():
        cjepa_src = Path(__file__).parents[1] / ".." / "cjepa" / "src"
        if not cjepa_src.exists():
            raise FileNotFoundError(f"C-JEPA src not found at {cjepa_src.resolve()}")
        if str(cjepa_src) not in sys.path:
            sys.path.insert(0, str(cjepa_src))
        from cjepa_predictor import MaskedSlotPredictor
        return f"MaskedSlotPredictor at {cjepa_src.resolve()}"
    all_ok &= check("C-JEPA MaskedSlotPredictor", check_cjepa)

    def check_hungarian():
        cjepa_src = Path(__file__).parents[1] / ".." / "cjepa" / "src"
        if str(cjepa_src) not in sys.path:
            sys.path.insert(0, str(cjepa_src))
        from custom_codes.hungarian import hungarian_matching_loss_AP
        return "OK"
    all_ok &= check("C-JEPA hungarian loss", check_hungarian)

    # ── VideoSAUR ─────────────────────────────────────────────────────────────
    def check_videosaur():
        # Ensure our vendored third_party/ takes precedence over cjepa/src/third_party/.
        # C-JEPA checks above insert cjepa/src at sys.path[0]; pin repo root before it.
        # Also purge any cached third_party.* entries from the wrong location.
        repo_root = str(Path(__file__).parents[1])
        if repo_root in sys.path:
            sys.path.remove(repo_root)
        sys.path.insert(0, repo_root)
        for key in list(sys.modules):
            if key == "third_party" or key.startswith("third_party."):
                del sys.modules[key]
        from third_party.videosaur.videosaur.modules.encoders import TimmExtractor, FrameEncoder
        from third_party.videosaur.videosaur.modules.groupers import SlotAttention
        return "TimmExtractor, FrameEncoder, SlotAttention OK"
    ok = check("VideoSAUR modules (third_party)", check_videosaur)
    if not ok:
        print(f"  {WARN} VideoSAUR import failed — check third_party/videosaur/")

    # ── Robo-JEPA src ─────────────────────────────────────────────────────────
    def check_src():
        import src.data.libero100_dataset as d
        import src.models.cjepa_predictor_adapter as a
        return "src.data, src.models OK"
    all_ok &= check("Robo-JEPA src package", check_src)

    # ── Quick forward pass ────────────────────────────────────────────────────
    def check_forward():
        import torch, sys
        cjepa_src = Path(__file__).parents[1] / ".." / "cjepa" / "src"
        if str(cjepa_src) not in sys.path:
            sys.path.insert(0, str(cjepa_src))
        from cjepa_predictor import MaskedSlotPredictor
        B, T_h, N, D = 2, 5, 7, 128
        model = MaskedSlotPredictor(num_slots=N, slot_dim=D, history_frames=T_h, pred_frames=3,
                                     num_masked_slots=2, depth=2, heads=4, dim_head=32, mlp_dim=256)
        x = torch.randn(B, T_h, N, D)
        out, idx = model(x)
        return f"in {list(x.shape)} -> out {list(out.shape)}, masked_idx {idx.tolist()}"
    all_ok &= check("MaskedSlotPredictor forward pass", check_forward)

    print("=" * 60)
    if all_ok:
        print(f"{PASS} All checks passed — ready to collect data and train.")
    else:
        print(f"{FAIL} Some checks failed — see above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
