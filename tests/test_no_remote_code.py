"""Regression tripwire: model loading must not use trust_remote_code.

All seven models in models.yaml have native transformers implementations.
trust_remote_code=True makes transformers prefer the repo's bundled modeling
code, which goes stale against the installed transformers version — the
Phi-3.5 repo's code crashed on transformers 4.57 with
"'DynamicCache' object has no attribute 'seen_tokens'". Native
implementations are maintained with the library; remote code is not.
"""
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_no_trust_remote_code_anywhere():
    # matches the argument being passed (comments mentioning it are fine)
    for script in SCRIPTS.glob("*.py"):
        assert "trust_remote_code=" not in script.read_text(), (
            f"{script.name} passes trust_remote_code; load models via their "
            f"native transformers implementations instead"
        )
