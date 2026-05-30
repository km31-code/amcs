"""Fly.io entrypoint.

This module is intentionally lightweight: it starts the health HTTP server
immediately (binding to 0.0.0.0:$PORT) and only then imports the heavier
paper-live daemon module.

This avoids Fly deploy warnings during cold starts when large dependencies
(numpy/pandas/torch/matplotlib) can take a while to import.
"""

from __future__ import annotations

import os
import threading

from amcs.live_plane.health_http import start_health_server


def main() -> None:
    os.environ.setdefault("AMCS_DISABLE_PAPER_LIVE_BOOT_HEALTH", "1")
    threading.Thread(target=start_health_server, daemon=True).start()

    # Import after health starts to keep cold-start latency off the HTTP path.
    from amcs.cli.run_paper_live_daemon import main as daemon_main

    daemon_main()


if __name__ == "__main__":
    main()
