import os
import sys

# httpx 0.28.1 cannot parse the `all://*[::1]` pattern this host derives from a
# bracketed NO_PROXY entry; keep the ambient proxy configuration out of tests.
for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
            "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(key, None)
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "localhost,127.0.0.1"

# Import the current text_agent checkout when one is supplied. Tests that need
# prompt v2 skip when the default checkout on sys.path is older.
path = os.environ.get("TEXT_AGENT_PATH")
if path:
    sys.path.insert(0, path)