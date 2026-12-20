"""``python -m erp_p2p_reconciliation_agent`` — same entry point as the CLI script."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
