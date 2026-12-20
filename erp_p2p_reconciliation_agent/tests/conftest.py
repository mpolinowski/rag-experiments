"""Suite-wide offline guarantees.

The CLI loads the repo .env (family pattern), which may carry live LangFuse
keys. Blanking them here — the loader uses override=False, so these stay
blank — keeps the offline suite from ever tracing: empty keys mean
"unconfigured" and run_pipeline runs untraced. Zero network, zero credentials.
"""

import pytest


@pytest.fixture(autouse=True)
def keep_langfuse_unconfigured(monkeypatch):
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.setenv(name, "")