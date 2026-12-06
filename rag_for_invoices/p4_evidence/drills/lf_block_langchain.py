"""P4 drill wrapper (leg 3): break ONLY the ``langfuse.langchain`` import.

The core ``langfuse`` package and the live server keep working (prompt
fetches succeed); only the LangChain callback wiring must fail, which is
the ``langfuse.langchain unavailable; tracing degraded`` path at
``langfuse_integration.py:627``. Runs the real CLI entrypoint afterwards.
"""
import sys


class _BlockLangfuseLangchain:
    """Meta-path finder that vetoes exactly one submodule."""

    def find_spec(self, name, path=None, target=None):
        if name == "langfuse.langchain":
            raise ImportError(
                "blocked for P4 drill: langfuse.langchain unavailable"
            )
        return None


sys.meta_path.insert(0, _BlockLangfuseLangchain())

from rag_for_invoices.main import main  # noqa: E402

sys.exit(main())
