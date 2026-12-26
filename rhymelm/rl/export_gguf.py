"""Convert a merged Slim BF16 Hugging Face checkpoint to quantized GGUF files via llama.cpp.

Builds llama-quantize + llama-cli (if not already present), converts merged_bf16
to F16 GGUF, quantizes to Q8_0 and Q4_K_M, writes SHA-256 checksums + sizes, and
runs a live generation smoke test from the quantized GGUF.

Usage (on Colab Linux GPU/CPU VM):
    python -m rhymelm.rl.export_gguf --merged-dir /content/slim-work/slim-nemotron4b/merged_bf16 \
        --out-dir /content/slim-work/slim-nemotron4b/gguf --name slim-v1-nemotron-4b
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


def run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, check=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_llama_cpp(llama_dir: Path) -> Path:
    if not llama_dir.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)])
    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    cli_bin = llama_dir / "build" / "bin" / "llama-cli"
    if not (quant_bin.exists() and cli_bin.exists()):
        run([
            "cmake", "-B", str(llama_dir / "build"), str(llama_dir),
            "-DGGML_CUDA=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
        ])
        nproc = str(os.cpu_count() or 4)
        run(["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "llama-cli", "-j", nproc])
    return llama_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--merged-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="slim-v1")
    ap.add_argument("--llama-dir", default="/content/llama.cpp")
    ap.add_argument("--quants", nargs="+", default=["Q8_0", "Q4_K_M"])
    ap.add_argument("--keep-f16", action="store_true")
    args = ap.parse_args()

    merged = Path(args.merged_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    llama_dir = ensure_llama_cpp(Path(args.llama_dir))

    # Install convert script requirements (gguf, sentencepiece) if missing
    run(["python3", "-m", "pip", "install", "-q", "gguf", "sentencepiece", "protobuf"])

    f16_path = out_dir / f"{args.name}-f16.gguf"
    run([
        "python3", str(llama_dir / "convert_hf_to_gguf.py"),
        str(merged), "--outfile", str(f16_path), "--outtype", "f16",
    ])

    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    artifacts = {}
    for q in args.quants:
        q_path = out_dir / f"{args.name}-{q.lower()}.gguf"
        run([str(quant_bin), str(f16_path), str(q_path), q])
        artifacts[q] = {
            "file": q_path.name,
            "bytes": q_path.stat().st_size,
            "mb": round(q_path.stat().st_size / (1024 * 1024), 2),
            "sha256": sha256_file(q_path),
        }

    if not args.keep_f16 and f16_path.exists():
        f16_path.unlink()

    # Live smoke check on smallest quant with llama-cli
    cli_bin = llama_dir / "build" / "bin" / "llama-cli"
    test_q = args.quants[-1]
    test_gguf = out_dir / artifacts[test_q]["file"]
    t0 = time.time()
    proc = subprocess.run(
        [
            str(cli_bin), "-m", str(test_gguf),
            "-sys", "You are Slim, a hip-hop lyricist trained to write original, tight 16-bar rap verses.",
            "-p", 'Write a 16-bar rap verse titled "Night Shift".',
            "-n", "220", "--temp", "0.85", "--top-p", "0.92",
            "--reasoning", "off", "--reasoning-budget", "0",
            "--single-turn", "--simple-io", "--no-display-prompt", "--log-disable",
        ],
        capture_output=True, text=True, timeout=180,
    )
    smoke_sec = round(time.time() - t0, 2)
    manifest = {
        "name": args.name,
        "merged_dir": str(merged),
        "artifacts": artifacts,
        "smoke_test": {
            "quant": test_q,
            "returncode": proc.returncode,
            "seconds": smoke_sec,
            "output_chars": len(proc.stdout),
            "preview": proc.stdout[:500],
        },
    }
    (out_dir / "gguf_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
