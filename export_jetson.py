"""
export_jetson.py
================
Exports a trained LRCNN-Large checkpoint to ONNX, then optionally builds a
TensorRT FP16 engine for fast inference on the Jetson Orin Nano.

Run this on the WORKSTATION (or on the Jetson itself if you prefer):

    Step 1 — export to ONNX (any machine with PyTorch):
        python export_jetson.py --weights lrcnn_large.pt --onnx lrcnn_large.onnx

    Step 2 — build TensorRT engine  (run on the Jetson, JetPack ≥ 6):
        trtexec --onnx=lrcnn_large.onnx \\
                --saveEngine=lrcnn_large_fp16.trt \\
                --fp16 \\
                --memPoolSize=workspace:1024

        or let this script call trtexec for you on the Jetson:
        python export_jetson.py --weights lrcnn_large.pt --onnx lrcnn_large.onnx \\
               --build-engine --engine lrcnn_large_fp16.trt

Notes for the Jetson Orin Nano:
  ─ LRCNN-Large (~13.5M params) takes ~2–6 ms per sample on Jetson Orin Nano
    GPU at FP16 after TensorRT compilation — still orders of magnitude faster
    than the paper's manifold optimization benchmark (tens of seconds per
    sample without the GPU offload this architecture enables).
  ─ FP16 is recommended. The model's phase-angle outputs are sensitive to
    very aggressive INT8 quantization without a proper calibration set.
  ─ The ONNX file is the portable intermediate. If JetPack gets updated on
    the Jetson, rebuild the .trt engine from the same .onnx; no need to
    re-export from PyTorch.
  ─ Dynamic batch axis is exported so a single engine handles B=1 (typical
    real-time edge inference) up to --max-batch (useful if the ECN services
    multiple users per AP in a multi-user extension).
"""

import argparse
import subprocess
import sys

import torch

from model_large import LRCNNLarge


# ─────────────────────────────────────────────────────────────────────────── #
#  Step 1: PyTorch → ONNX
# ─────────────────────────────────────────────────────────────────────────── #

def export_onnx(weights_path: str, onnx_path: str, opset: int = 17):
    """Load checkpoint and export to ONNX with a dynamic batch dimension."""
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    N            = ckpt["N"]
    saved_args   = ckpt.get("args", {})
    head_hidden  = saved_args.get("head_hidden",  768)
    dropout      = saved_args.get("dropout",       0.2)
    expand_ratio = saved_args.get("expand_ratio",    6)

    model = LRCNNLarge(N, head_hidden=head_hidden,
                        dropout=dropout, expand_ratio=expand_ratio)

    # Strip DataParallel prefix if the checkpoint was saved from multi-GPU
    state = ckpt["model_state"]
    if any(k.startswith("module.") for k in state):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()

    dummy = torch.randn(1, 2, N + 1, N + 1)

    torch.onnx.export(
    model,
    dummy,
    onnx_path,
    export_params=True,
    input_names=["R_bar"],
    output_names=["theta_bar"],
    opset_version=opset,
    dynamic_axes={
        "R_bar": {0: "batch"},
        "theta_bar": {0: "batch"},
    },
    do_constant_folding=True,
)

    # Quick shape sanity check via onnxruntime if available
    try:
        import onnxruntime as ort
        import numpy as np
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        out  = sess.run(None, {"R_bar": dummy.numpy()})[0]
        assert out.shape == (1, N), f"unexpected output shape {out.shape}"
        print(f"  ONNX verification passed (ORT output: {out.shape})")
    except ImportError:
        print("  (onnxruntime not installed — skipping ONNX verification)")

    print(f"Exported  N={N}  →  {onnx_path}")
    return N


# ─────────────────────────────────────────────────────────────────────────── #
#  Step 2: ONNX → TensorRT engine  (run on Jetson)
# ─────────────────────────────────────────────────────────────────────────── #

def build_trt_engine(onnx_path: str, engine_path: str, N: int,
                      precision: str = "fp16", max_batch: int = 8,
                      workspace_mb: int = 1024):
    """
    Calls trtexec (ships with JetPack on the Jetson) to compile the ONNX
    model into a TensorRT engine optimised for the Jetson Orin Nano's GPU.

    trtexec ships at /usr/src/tensorrt/bin/trtexec on JetPack 6.
    Add it to PATH:
        export PATH=$PATH:/usr/src/tensorrt/bin
    """
    sp = f"R_bar:1x2x{N+1}x{N+1}"
    op = f"R_bar:{max_batch}x2x{N+1}x{N+1}"
    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--minShapes={sp}",
        f"--optShapes={sp}",
        f"--maxShapes={op}",
        f"--memPoolSize=workspace:{workspace_mb}",
        "--verbose",
    ]
    if precision == "fp16":
        cmd.append("--fp16")
    elif precision == "int8":
        cmd += ["--int8", "--fp16"]   # fp16 fallback where INT8 calib is absent

    print("Running:", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
        print(f"\nBuilt TensorRT engine  →  {engine_path}")
        print("  Copy this .trt file to the Jetson if you built it off-device.")
    except FileNotFoundError:
        print(
            "\nERROR: 'trtexec' not found.\n"
            "  On the Jetson Orin Nano (JetPack 6):\n"
            "    export PATH=$PATH:/usr/src/tensorrt/bin\n"
            "  or: sudo apt install tensorrt\n",
            file=sys.stderr,
        )
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: trtexec failed with return code {e.returncode}", file=sys.stderr)
        sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────── #
#  CLI
# ─────────────────────────────────────────────────────────────────────────── #

def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Export LRCNN-Large to ONNX and (optionally) TensorRT."
    )
    ap.add_argument("--weights",       required=True,  help="trained .pt checkpoint")
    ap.add_argument("--onnx",          default="lrcnn_large.onnx")
    ap.add_argument("--opset",  type=int, default=17)
    ap.add_argument("--build-engine",  action="store_true",
                    help="also invoke trtexec (run on the Jetson)")
    ap.add_argument("--engine",        default="lrcnn_large_fp16.trt")
    ap.add_argument("--precision",     choices=["fp16", "int8"], default="fp16")
    ap.add_argument("--max-batch",     type=int, default=8)
    ap.add_argument("--workspace-mb",  type=int, default=1024)
    args = ap.parse_args()

    print("\n── Step 1: PyTorch → ONNX ──────────────────────────────────────")
    N = export_onnx(args.weights, args.onnx, opset=args.opset)

    if args.build_engine:
        print("\n── Step 2: ONNX → TensorRT (requires trtexec) ─────────────────")
        build_trt_engine(args.onnx, args.engine, N,
                          precision=args.precision,
                          max_batch=args.max_batch,
                          workspace_mb=args.workspace_mb)


if __name__ == "__main__":
    main()