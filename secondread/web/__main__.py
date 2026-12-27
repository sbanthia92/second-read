"""``python -m secondread.web``: serve the page on ``$PORT`` (default 8080).

``SECONDREAD_FAKE=1`` serves the offline demo pipeline, which needs no keys.
"""

from __future__ import annotations

import os

import uvicorn

from secondread.mcp_local.main import configure_logging
from secondread.web.server import create_app


def main() -> None:
    configure_logging()
    uvicorn.run(
        create_app(),
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8080")),
        access_log=False,
        log_config=None,
        server_header=False,
        # Reviews still running at shutdown are lost either way; do not hang on open polls.
        timeout_graceful_shutdown=5,
    )


if __name__ == "__main__":
    main()
