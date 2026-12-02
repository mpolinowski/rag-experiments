"""Tests for the A/B evaluation harness (evaluate.py, project root).

``evaluate.py`` lives outside the package on purpose — it's a POC script,
not importable library surface. We load it via ``importlib`` and test the
pure parts (dataset loader, scorer, CLI verdict) with no agent and no
Ollama. The two run-path tests monkeypatch ``agent.chat`` so that nothing
here touches the network.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def evaluate_mod():
    spec = importlib.util.spec_from_file_location("evaluate", PROJECT_ROOT / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sample_dataset(tmp_path: Path) -> Path:
    path = tmp_path / "ab_dataset.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "q1",
                        "question": "How many boxes did we order?",
                        "match": {"any": ["re:\\b99\\b", "ninety-nine"]},
                    }
                ),
                json.dumps(
                    {
                        "id": "q2",
                        "question": "Who billed 5.00 to Acme?",
                        "match": {"all": [["Acme"], ["5.00", "$5.00"]]},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


class TestLoadDataset:
    def test_returns_valid_rows_in_file_order(self, evaluate_mod, sample_dataset):
        rows = evaluate_mod.load_dataset(sample_dataset)
        assert [row["id"] for row in rows] == ["q1", "q2"]
        assert rows[0]["question"] == "How many boxes did we order?"

    def test_ignores_trailing_blank_lines(self, evaluate_mod, sample_dataset):
        sample_dataset.write_text(sample_dataset.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")
        rows = evaluate_mod.load_dataset(sample_dataset)
        assert [row["id"] for row in rows] == ["q1", "q2"]

    def test_missing_dataset_file_is_a_usage_error(self, evaluate_mod, tmp_path):
        with pytest.raises(evaluate_mod.UsageError, match="dataset not found"):
            evaluate_mod.load_dataset(tmp_path / "nope.jsonl")

    def test_invalid_json_line_names_the_line(self, evaluate_mod, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text('{"id": "ok", "question": "q", "match": {"any": ["x"]}}\n{oops\n', encoding="utf-8")
        with pytest.raises(evaluate_mod.UsageError, match=r"bad\.jsonl:2: invalid JSON"):
            evaluate_mod.load_dataset(path)

    def test_duplicate_question_ids_are_a_usage_error(self, evaluate_mod, tmp_path):
        path = tmp_path / "dupes.jsonl"
        row_a = {"id": "q1", "question": "a?", "match": {"any": ["1"]}}
        row_b = {"id": "q1", "question": "b?", "match": {"any": ["2"]}}
        path.write_text(json.dumps(row_a) + "\n" + json.dumps(row_b) + "\n", encoding="utf-8")
        with pytest.raises(evaluate_mod.UsageError, match="duplicate question id 'q1'"):
            evaluate_mod.load_dataset(path)

    def test_dataset_without_questions_is_a_usage_error(self, evaluate_mod, tmp_path):
        path = tmp_path / "empty.jsonl"
        path.write_text("\n\n", encoding="utf-8")
        with pytest.raises(evaluate_mod.UsageError, match="no questions"):
            evaluate_mod.load_dataset(path)

    def test_non_object_rows_are_a_usage_error(self, evaluate_mod, tmp_path):
        path = tmp_path / "rows.jsonl"
        path.write_text('["q1", "q2"]\n', encoding="utf-8")
        with pytest.raises(evaluate_mod.UsageError, match="row must be a JSON object"):
            evaluate_mod.load_dataset(path)

    def test_blank_question_is_a_usage_error(self, evaluate_mod, tmp_path):
        path = tmp_path / "blank.jsonl"
        path.write_text('{"id": "q1", "question": "   ", "match": {"any": ["x"]}}\n', encoding="utf-8")
        with pytest.raises(evaluate_mod.UsageError, match="missing or empty 'question'"):
            evaluate_mod.load_dataset(path)

    def test_match_with_both_any_and_all_is_a_usage_error(self, evaluate_mod, tmp_path):
        path = tmp_path / "both.jsonl"
        path.write_text(
            '{"id": "q1", "question": "q", "match": {"any": ["a"], "all": [["b"]]}}\n',
            encoding="utf-8",
        )
        with pytest.raises(evaluate_mod.UsageError, match="exactly one of 'any' / 'all'"):
            evaluate_mod.load_dataset(path)

    def test_any_spec_that_is_not_a_list_is_a_usage_error(self, evaluate_mod, tmp_path):
        path = tmp_path / "scalar.jsonl"
        path.write_text('{"id": "q1", "question": "q", "match": {"any": "x"}}\n', encoding="utf-8")
        with pytest.raises(evaluate_mod.UsageError, match=r"match\[any\] must be a non-empty list"):
            evaluate_mod.load_dataset(path)

    def test_blank_match_entries_are_a_usage_error(self, evaluate_mod, tmp_path):
        path = tmp_path / "blank-entry.jsonl"
        path.write_text('{"id": "q1", "question": "q", "match": {"any": [""]}}\n', encoding="utf-8")
        with pytest.raises(evaluate_mod.UsageError, match="entries must be non-blank strings"):
            evaluate_mod.load_dataset(path)

    def test_non_string_match_entries_are_a_usage_error(self, evaluate_mod, tmp_path):
        path = tmp_path / "number.jsonl"
        path.write_text('{"id": "q1", "question": "q", "match": {"any": [42]}}\n', encoding="utf-8")
        with pytest.raises(evaluate_mod.UsageError, match="entries must be non-blank strings"):
            evaluate_mod.load_dataset(path)

    def test_all_groups_must_be_lists(self, evaluate_mod, tmp_path):
        path = tmp_path / "flat.jsonl"
        path.write_text(
            '{"id": "q1", "question": "q", "match": {"all": [["a"], "b"]}}\n',
            encoding="utf-8",
        )
        with pytest.raises(evaluate_mod.UsageError, match="'all' must be a list of value lists"):
            evaluate_mod.load_dataset(path)


class TestScoreQuestion:
    def test_any_spec_passes_when_one_entry_hits(self, evaluate_mod):
        row = {"id": "x", "question": "q", "match": {"any": ["10,361.75", "10361.75"]}}
        assert evaluate_mod.score_question(row, "Invoice total is $10,361.75.")
        assert evaluate_mod.score_question(row, "the total was 10361.75")

    def test_any_spec_misses_when_no_entry_hits(self, evaluate_mod):
        row = {"id": "x", "question": "q", "match": {"any": ["10,361.75", "10361.75"]}}
        assert not evaluate_mod.score_question(row, "the total was 13,000.00")

    def test_all_spec_requires_every_group_to_hit(self, evaluate_mod):
        row = {"id": "x", "question": "q", "match": {"all": [["Murphy King"], ["142,016.88", "142016.88"]]}}
        assert evaluate_mod.score_question(row, "Murphy King — 142,016.88")
        assert not evaluate_mod.score_question(row, "Murphy King, total: 99.00")  # missing the value
        assert not evaluate_mod.score_question(row, "Bill 142,016.88 to someone else")  # missing the name

    def test_regex_entries_respect_word_boundaries_and_case(self, evaluate_mod):
        row = {"id": "x", "question": "q", "match": {"any": ["re:\\b13\\b"]}}
        assert evaluate_mod.score_question(row, "the count is exactly 13")
        assert not evaluate_mod.score_question(row, "I counted 133 invoices")

    def test_plain_entries_are_case_insensitive_substrings(self, evaluate_mod):
        row = {"id": "x", "question": "q", "match": {"any": ["Murphy King"]}}
        assert evaluate_mod.score_question(row, "The customer was MURPHY KING.")

    def test_blank_answer_never_matches(self, evaluate_mod):
        row = {"id": "x", "question": "q", "match": {"any": ["anything"]}}
        assert not evaluate_mod.score_question(row, "")


class TestMain:
    @staticmethod
    def _fake_run_variant(evaluate_mod, monkeypatch, matched_for: set[str]):
        def fake_run_variant(label, rows, limit):
            selected = rows if limit is None else rows[:limit]
            results = [
                {
                    "id": r["id"],
                    "question": r["question"],
                    "answer": "see the trace",
                    "matched": label in matched_for,
                }
                for r in selected
            ]
            return results, []

        monkeypatch.setattr(evaluate_mod, "run_variant", fake_run_variant)

    def test_bogus_order_is_a_usage_error(self, evaluate_mod, capsys, sample_dataset):
        rc = evaluate_mod.main(["--dataset", str(sample_dataset), "--order", "testing,testing"])
        captured = capsys.readouterr()
        assert rc == 2
        assert "usage error" in captured.err

    def test_limit_below_one_is_a_usage_error(self, evaluate_mod, capsys, sample_dataset):
        rc = evaluate_mod.main(["--dataset", str(sample_dataset), "--limit", "0"])
        captured = capsys.readouterr()
        assert rc == 2
        assert "--limit must be >= 1" in captured.err

    def test_missing_dataset_is_a_usage_error(self, evaluate_mod, capsys, tmp_path):
        rc = evaluate_mod.main(["--dataset", str(tmp_path / "nope.jsonl")])
        captured = capsys.readouterr()
        assert rc == 2
        assert "dataset not found" in captured.err

    def test_equal_scores_keep_production(self, evaluate_mod, capsys, monkeypatch, sample_dataset):
        # GIVEN both variants answer the same gold questions
        self._fake_run_variant(evaluate_mod, monkeypatch, {"production", "testing"})

        # WHEN the harness scores them
        rc = evaluate_mod.main(["--dataset", str(sample_dataset)])

        # THEN the verdict keeps production (and the harness itself succeeded)
        out = capsys.readouterr().out
        assert rc == 0
        assert "testing 2 = production 2" in out
        assert "keep production" in out

    def test_testing_better_recommends_a_perturbed_re_run(self, evaluate_mod, capsys, monkeypatch, sample_dataset):
        self._fake_run_variant(evaluate_mod, monkeypatch, {"testing"})

        rc = evaluate_mod.main(["--dataset", str(sample_dataset)])

        out = capsys.readouterr().out
        assert rc == 0
        assert "testing 2 > production 0" in out
        assert "looks better" in out
        assert "re-run before shipping" in out

    def test_testing_worse_tells_the_user_to_inspect_the_traces(
        self, evaluate_mod, capsys, monkeypatch, sample_dataset
    ):
        self._fake_run_variant(evaluate_mod, monkeypatch, {"production"})

        rc = evaluate_mod.main(["--dataset", str(sample_dataset)])

        out = capsys.readouterr().out
        assert rc == 0
        assert "testing 0 < production 2" in out
        assert "Langfuse" in out

    def test_agent_failures_exit_one_but_the_report_still_prints(
        self, evaluate_mod, capsys, monkeypatch, sample_dataset
    ):
        failed_msgs = []

        def flaky_run_variant(label, rows, limit):
            if label != "testing":
                return [
                    {"id": r["id"], "question": r["question"], "answer": "42", "matched": True} for r in rows
                ], []
            # testing agent raised on every question — the harness keeps going:
            results = [
                {"id": r["id"], "question": r["question"], "answer": None, "matched": False} for r in rows
            ]
            failed_msgs.extend(f"{label}/{r['id']}: RuntimeError: ollama down" for r in rows)
            return results, failed_msgs

        monkeypatch.setattr(evaluate_mod, "run_variant", flaky_run_variant)

        rc = evaluate_mod.main(["--dataset", str(sample_dataset)])

        out = capsys.readouterr().out
        assert rc == 1
        assert "ollama down" in out  # failure message still in the report
        assert "MISS q1" in out
        assert "testing: 0/2 matched" in out
        assert "production: 2/2 matched" in out


class TestRunVariantAgainstAgent:
    def test_pins_label_tags_and_metadata_for_each_question(self, evaluate_mod, monkeypatch, sample_dataset):
        from rag_for_invoices import agent

        calls = []

        def fake_chat(question, session_id=None, label=None, tags=(), metadata=None, model=None, cfg=None, skills_label=None):
            calls.append(
                {
                    "question": question,
                    "session_id": session_id,
                    "label": label,
                    "tags": tags,
                    "metadata": metadata,
                    "skills_label": skills_label,
                }
            )
            return "the answer is 42"  # deliberately not in the gold strings

        monkeypatch.setattr(agent, "chat", fake_chat)
        rows = evaluate_mod.load_dataset(sample_dataset)

        results, errors = evaluate_mod.run_variant("testing", rows, None)

        assert errors == []
        assert [r["id"] for r in results] == ["q1", "q2"]
        assert all(r["matched"] is False for r in results)
        for call, qid in zip(calls, ("q1", "q2"), strict=True):
            assert call["label"] == "testing"
            assert "experiment: ab-eval" in call["tags"]
            assert "variant: testing" in call["tags"]
            assert f"question: {qid}" in call["tags"]
            assert call["metadata"]["question_id"] == qid
            assert call["session_id"].startswith("ab-eval-testing-")

    def test_a_raising_agent_counts_the_question_as_a_miss_keeps_going(
        self, evaluate_mod, monkeypatch, sample_dataset
    ):
        from rag_for_invoices import agent

        def flaky_chat(question, **kwargs):
            raise RuntimeError("ollama down")

        monkeypatch.setattr(agent, "chat", flaky_chat)
        rows = evaluate_mod.load_dataset(sample_dataset)

        results, errors = evaluate_mod.run_variant("production", rows, 1)

        assert [r["id"] for r in results] == ["q1"]
        assert results[0]["matched"] is False
        assert errors == ["production/q1: RuntimeError: ollama down"]

    def test_default_run_passes_no_skills_pin_to_chat(self, evaluate_mod, monkeypatch, sample_dataset):
        from rag_for_invoices import agent

        calls = []

        def fake_chat(question, **kwargs):
            calls.append(kwargs)
            return "no"

        monkeypatch.setattr(agent, "chat", fake_chat)
        rows = evaluate_mod.load_dataset(sample_dataset)

        # WHEN we do not name an R3 arm:
        results, errors = evaluate_mod.run_variant("testing", rows, None)

        # THEN the skill pin is off (None) but the prompt label is still pinned:
        assert errors == []
        assert results
        assert all(call["skills_label"] is None for call in calls)
        assert all(call["label"] == "testing" for call in calls)

    def test_r3_arm_threads_skills_label_to_chat_without_touching_prompt_label(
        self, evaluate_mod, monkeypatch, sample_dataset
    ):
        from rag_for_invoices import agent

        calls = []

        def fake_chat(question, **kwargs):
            calls.append(kwargs)
            return "no"

        monkeypatch.setattr(agent, "chat", fake_chat)
        rows = evaluate_mod.load_dataset(sample_dataset)

        # WHEN an R3 arm pins the skill text:
        results, errors = evaluate_mod.run_variant(
            "production", rows, None, skills_label="staging"
        )

        # THEN the skill pin is the arm and the prompt label stays the pin:
        assert errors == []
        assert results
        assert all(call["skills_label"] == "staging" for call in calls)
        assert all(call["label"] == "production" for call in calls)
