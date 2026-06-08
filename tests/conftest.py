"""Set Space/OAuth env defaults before any test imports ``space/app.py``.

Mirrors the QVerify / QAgent conftest. The QRoute Space has no OAuth gating (it is
fully open), so these defaults are harmless, but they keep the test environment
identical across the three projects. ``setdefault`` never overrides HF runtime
values.
"""

import os

os.environ.setdefault("SYSTEM", "spaces")
os.environ.setdefault("SPACE_ID", "Laborator/qroute")
os.environ.setdefault("OAUTH_CLIENT_ID", "ci-dummy")
os.environ.setdefault("OAUTH_CLIENT_SECRET", "ci-dummy")
os.environ.setdefault("OAUTH_SCOPES", "openid profile")
os.environ.setdefault("OPENID_PROVIDER_URL", "https://huggingface.co")
