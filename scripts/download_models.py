"""Pre-download all models from configs/models.yaml into the HF cache.

Run this on a machine with internet access before launching GPU jobs.
If the GPU jobs run with HF_HUB_OFFLINE=1 they will fail fast when a model
is missing from the cache, rather than trying to download inside a GPU
allocation.

Usage:
    export HF_HOME=/path/to/huggingface_cache   # optional
    python scripts/download_models.py
"""
from pathlib import Path
import argparse
import sys

import yaml


def load_model_ids(models_yaml):
    with open(models_yaml, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return [model["hf_id"] for model in config["models"].values()]


def download_all(models_yaml, download_fn=None):
    """Download every model; returns the list that succeeded.

    A failure (e.g. a gated repo needing `huggingface-cli login`) is
    reported but does not stop the remaining downloads.
    """
    if download_fn is None:
        from huggingface_hub import snapshot_download

        def download_fn(repo_id):
            snapshot_download(repo_id=repo_id)

    downloaded = []
    failed = []

    for hf_id in load_model_ids(models_yaml):
        print(f"Downloading {hf_id} ...", flush=True)
        try:
            download_fn(hf_id)
        except Exception as e:
            print(f"FAILED {hf_id}: {e}", flush=True)
            failed.append(hf_id)
            continue
        downloaded.append(hf_id)

    print("=" * 70)
    print(f"Downloaded: {len(downloaded)}, failed: {len(failed)}")
    for hf_id in failed:
        print(f"  FAILED: {hf_id}")
    if failed:
        print("Note: gated repos (e.g. meta-llama) need `huggingface-cli login` first.")

    return downloaded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="configs/models.yaml")
    args = parser.parse_args()

    models_yaml = Path(args.models)
    downloaded = download_all(models_yaml)

    if len(downloaded) < len(load_model_ids(models_yaml)):
        sys.exit(1)


if __name__ == "__main__":
    main()
