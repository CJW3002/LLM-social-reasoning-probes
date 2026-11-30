"""Fix 7: pre-download script must cover every model in models.yaml."""
from pathlib import Path

import download_models as dm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_YAML = PROJECT_ROOT / "configs" / "models.yaml"


def test_load_model_ids_reads_all_models():
    hf_ids = dm.load_model_ids(MODELS_YAML)

    assert len(hf_ids) == 7
    assert len(set(hf_ids)) == 7
    assert "meta-llama/Meta-Llama-3.1-8B-Instruct" in hf_ids


def test_download_all_calls_downloader_once_per_model():
    downloaded = []

    def fake_download(repo_id):
        downloaded.append(repo_id)

    result = dm.download_all(MODELS_YAML, download_fn=fake_download)

    assert sorted(downloaded) == sorted(dm.load_model_ids(MODELS_YAML))
    assert result == downloaded


def test_download_all_continues_after_a_failure():
    attempted = []

    def flaky_download(repo_id):
        attempted.append(repo_id)
        if len(attempted) == 2:
            raise RuntimeError("gated repo: authentication required")

    result = dm.download_all(MODELS_YAML, download_fn=flaky_download)

    assert len(attempted) == 7
    assert len(result) == 6
