"""P6 — prompt resolution and contract text.

Two claims: (1) resolution order — env var wins when non-blank, the
hardcoded POC text serves as the fallback, and the four registry names are
stable (P7 registers exactly these with Langfuse); (2) the fallback contract
text actually says what the agent is built to obey — quote "ERROR" verbatim,
never invent values, query_invoices before answering, vector only below the
cutoff, raw file only on request.
"""

from rag_for_invoices import prompts


def test_registry_names_are_stable_and_complete():
    assert prompts.prompt_names() == (
        "system",
        "retrieval-guidance",
        "extraction-json",
        "extraction-md",
    )


def test_lookup_by_registry_name_matches_dedicated_resolvers():
    assert prompts.get_prompt("system") == prompts.system_prompt()
    assert prompts.get_prompt("retrieval-guidance") == prompts.retrieval_guidance()
    assert prompts.get_prompt("extraction-json") == prompts.extraction_json_instruction()
    assert prompts.get_prompt("extraction-md") == prompts.extraction_md_instruction()


def test_env_override_wins_for_every_slot(monkeypatch):
    pairs = [
        ("PROMPT_SYSTEM", lambda: prompts.system_prompt()),
        ("PROMPT_RETRIEVAL_GUIDANCE", lambda: prompts.retrieval_guidance()),
        ("PROMPT_EXTRACTION_JSON", lambda: prompts.extraction_json_instruction()),
        ("PROMPT_EXTRACTION_MD", lambda: prompts.extraction_md_instruction()),
    ]
    assert {name for name in prompts.prompt_names()} == {
        "system", "retrieval-guidance", "extraction-json", "extraction-md"
    }  # one env slot per prompt slot, all four covered below
    for env_var, resolve in pairs:
        monkeypatch.setenv(env_var, f"CUSTOM-{env_var}")
        assert resolve() == f"CUSTOM-{env_var}"


def test_blank_env_degrades_to_fallback(monkeypatch):
    monkeypatch.setenv("PROMPT_SYSTEM", "   ")
    assert prompts.system_prompt() == prompts.SYSTEM_PROMPT_FALLBACK

    monkeypatch.delenv("PROMPT_EXTRACTION_JSON", raising=False)
    assert prompts.extraction_json_instruction() == prompts.EXTRACTION_JSON_FALLBACK


def test_extraction_fallbacks_are_the_glmc_locked_text():
    # GLM-OCR is prompt-limited: these exact strings are the contract,
    # a paraphrase is a regression, not a refactor.
    assert prompts.EXTRACTION_JSON_FALLBACK == "请按下列JSON格式输出图中信息:"
    assert prompts.EXTRACTION_MD_FALLBACK == "Text Recognition:"


def test_system_fallback_pins_the_retrieval_contract():
    text = prompts.SYSTEM_PROMPT_FALLBACK
    assert "bm25_search" in text
    assert "query_invoices" in text
    assert "get_ground_truth" in text
    # "ERROR" must be treated as data, never repaired
    assert '"ERROR"' in text
    assert "verbatim" in text
    assert "never invent" in text.lower()
    # structured facts outrank relevance: query_invoices before answering
    assert "call query_invoices first" in text
    # vector is the slow path, below-cutoff only
    assert "above_cutoff" in text
    assert "vector_search" in text
    # raw file / markdown only when explicitly asked
    assert "explicitly asks for the raw file" in text
    assert "image_path" in text and "clean_text" in text
    # invoice number is a bm25 token, not a query_invoices filter (there is none)
    assert "invoice number" in text
    # multiple matching invoices never get blended or merged silently
    assert "never blend fields across invoices" in text
    assert "unless the user explicitly asks for an aggregate" in text
    # stored values survive verbatim, answers follow the user's language
    assert "exactly as stored" in text
    assert "user's language" in text


def test_retrieval_guidance_fallback_documents_all_four_tools():
    text = prompts.RETRIEVAL_GUIDANCE_FALLBACK
    for tool in ("bm25_search", "vector_search", "get_ground_truth", "query_invoices"):
        assert tool in text, f"guidance missing mechanics for {tool}"
    assert "cutoff" in text  # the contract's gate must be explained
    assert "Zero rows is a complete, valid answer" in text
