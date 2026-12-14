"""Download the official BreastMNIST (128x128) dataset from Zenodo and verify MD5."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import BREASTMNIST_128_MD5, BREASTMNIST_128_URL, RAW_NPZ_PATH


def compute_md5(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex MD5 digest of a file."""
    hasher = hashlib.md5()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _download_with_urllib(url: str, dest: Path, timeout: int = 120) -> None:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "Accept": "*/*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) if total and total.isdigit() else None
        downloaded = 0
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total_bytes:
                pct = 100.0 * downloaded / total_bytes
                print(
                    f"\rDownloading: {downloaded / (1024 * 1024):.2f} / "
                    f"{total_bytes / (1024 * 1024):.2f} MB ({pct:.1f}%)",
                    end="",
                    flush=True,
                )
        if total_bytes:
            print()


def _download_with_curl(url: str, dest: Path) -> None:
    cmd = ["curl", "-fL", "--retry", "3", "-o", str(dest), url]
    subprocess.run(cmd, check=True)


def download_breastmnist_128(
    output_path: Path = RAW_NPZ_PATH,
    expected_md5: str = BREASTMNIST_128_MD5,
    force: bool = False,
) -> Path:
    """Download breastmnist_128.npz atomically and verify its MD5 checksum."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not force:
        actual_md5 = compute_md5(output_path)
        if actual_md5 == expected_md5:
            print(f"Dataset already present and verified: {output_path} (MD5: {actual_md5})")
            return output_path
        print(
            f"Existing file MD5 mismatch ({actual_md5} != {expected_md5}); re-downloading..."
        )

    tmp_path = output_path.with_suffix(".npz.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    print(f"Fetching BreastMNIST 128x128 from:\n  {BREASTMNIST_128_URL}")
    try:
        _download_with_urllib(BREASTMNIST_128_URL, tmp_path)
    except Exception as exc:
        print(f"urllib download failed ({exc}); trying curl fallback...")
        if tmp_path.exists():
            tmp_path.unlink()
        _download_with_curl(BREASTMNIST_128_URL, tmp_path)

    actual_md5 = compute_md5(tmp_path)
    if actual_md5 != expected_md5:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"MD5 verification failed for {tmp_path}: got {actual_md5}, expected {expected_md5}"
        )

    tmp_path.replace(output_path)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Downloaded and verified {output_path} ({size_mb:.2f} MB, MD5: {actual_md5})")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download official BreastMNIST (128x128) MedMNIST v2+ dataset."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RAW_NPZ_PATH,
        help="Destination path for breastmnist_128.npz",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if file already exists and matches MD5",
    )
    args = parser.parse_args()
    download_breastmnist_128(output_path=args.output, force=args.force)


if __name__ == "__main__":
    main()
