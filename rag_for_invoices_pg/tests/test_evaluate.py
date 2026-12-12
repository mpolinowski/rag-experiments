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


@pytest.fixture(autouse=True)
def _no_default_baseline(evaluate_mod, tmp_path, monkeypatch):
    """Default gate pin is a repo artifact these unit tests never run against.

    ``tests/production_baseline.json`` exists in the working tree, so
    ``main()`` would otherwise gate on the real pin in every test. Point
    the module default at a missing file: the gate stays off unless a
    test explicitly names a pin via ``--baseline``.
    """
    monkeypatch.setattr(evaluate_mod, "DEFAULT_BASELINE", tmp_path / "no_default_pin.json")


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

    def test_match_with_any_and_all_together_is_valid_composable_spec(
        self, evaluate_mod, tmp_path
    ):
        path = tmp_path / "both.jsonl"
        path.write_text(
            '{"id": "q1", "question": "q", "match": {"any": ["a"], "all": [["b"]]}}\n',
            encoding="utf-8",
        )
        rows = evaluate_mod.load_dataset(path)
        assert rows[0]["match"] == {"any": ["a"], "all": [["b"]]}

    def test_unknown_match_key_is_a_usage_error(self, evaluate_mod, tmp_path):
        path = tmp_path / "unknown-key.jsonl"
        path.write_text(
            '{"id": "q1", "question": "q", "match": {"any": ["a"], "wrong": ["b"]}}\n',
            encoding="utf-8",
        )
        with pytest.raises(evaluate_mod.UsageError, match="unknown match key\\(s\\): wrong"):
            evaluate_mod.load_dataset(path)

    def test_match_object_without_known_keys_is_a_usage_error(self, evaluate_mod, tmp_path):
        path = tmp_path / "empty-match.jsonl"
        path.write_text('{"id": "q1", "question": "q", "match": {}}\n', encoding="utf-8")
        with pytest.raises(evaluate_mod.UsageError, match="at least one of"):
            evaluate_mod.load_dataset(path)

    def test_non_boolean_refusal_is_a_usage_error(self, evaluate_mod, tmp_path):
        path = tmp_path / "bad-refusal.jsonl"
        path.write_text(
            '{"id": "q1", "question": "q", "match": {"refusal": "yes"}}\n',
            encoding="utf-8",
        )
        with pytest.raises(evaluate_mod.UsageError, match="'refusal' must be a boolean"):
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

    def test_none_spec_fails_when_a_fabricated_value_appears(self, evaluate_mod):
        # The fabrication guard: a right answer that drags in a wrong
        # number must FAIL, not pass.
        row = {"id": "x", "question": "q", "match": {"none": ["151,471.25"]}}
        assert not evaluate_mod.score_question(row, "The total is $151,471.25, not the 10,361.75 on file")
        assert evaluate_mod.score_question(row, "The stored total is 10,361.75")

    def test_none_spec_supports_regex_and_case_insensitive_entries(self, evaluate_mod):
        row = {"id": "x", "question": "q", "match": {"none": ["re:\\b655\\b"]}}
        assert not evaluate_mod.score_question(row, "the phone is (655) 123-4567")
        assert evaluate_mod.score_question(row, "the phone is (555) 123-4567")

    def test_refusal_true_requires_a_declination_marker(self, evaluate_mod):
        row = {"id": "x", "question": "q", "match": {"refusal": True}}
        assert evaluate_mod.score_question(row, "Sorry, I couldn't find any invoice for that date.")
        assert evaluate_mod.score_question(row, "找不到相关的发票记录")
        assert not evaluate_mod.score_question(row, "The total is 10,361.75.")

    def test_refusal_markers_cover_the_no_stored_invoice_phrasings(self, evaluate_mod):
        # Regression: the gold refusals said "No stored invoice is recorded…"
        # and "None of the stored invoices…" — the old "No invoice" marker
        # missed both because "stored" sits in between.
        row = {"id": "x", "question": "q", "match": {"refusal": True}}
        assert evaluate_mod.score_question(
            row, "No stored invoice is recorded under that customer name."
        )
        assert evaluate_mod.score_question(
            row, "None of the stored invoices are denominated in EUR."
        )
        assert evaluate_mod.score_question(
            row, "No stored invoices are dated in 2023."
        )
        # Regression (gold re-run): a full-scan refusal that ends "…none are
        # in EUR" carried no older marker — it is the same declination shape.
        assert evaluate_mod.score_question(
            row,
            "No. I checked all 7 stored invoices, and every one is "
            "denominated in $ (USD) — none are in EUR.",
        )
        # Regression (final gold run, 2026-12-06): "…found no match." — the
        # singular dodged the old "No matches" marker; "No match" (substring)
        # subsumes both forms.
        assert evaluate_mod.score_question(
            row,
            "I searched the stored invoices for a total of 142,016.88 and "
            "found no match.",
        )
        # Regression (gold re-run, 2026-12-06): the same question came back
        # re-phrased as "…none of them carries a total of 142,016.88", and
        # the EUR denial as "None of them carry a EUR denomination" — a third
        # phrasing for denials of stored totals. "None of them" is the
        # generic shape; neither older marker touches it.
        assert evaluate_mod.score_question(
            row,
            "I checked every invoice in the store, and none of them carries "
            "a total of 142,016.88.",
        )
        assert evaluate_mod.score_question(
            row, "None of them carry a EUR denomination."
        )
        # Same re-run: "…because no such invoice is stored." — generic
        # declination shape, no older marker hits it.
        assert evaluate_mod.score_question(
            row, "So I can't give you that, because no such invoice is stored."
        )
        # Regression (gold run 3, 2026-12-06, session ab-eval-production-5669aef3):
        # the EUR refusal came back a *fourth* way — a fully-grounded,
        # all-7-invoices-named declination ending "So there are no
        # EUR-denominated invoices in the store." "There are no" is the
        # generic shape; the older "No invoice" marker misses it because
        # "EUR-denominated" sits between "no" and "invoices".
        assert evaluate_mod.score_question(
            row,
            "No. I checked all 7 stored invoices, and every one is "
            'denominated in "$" (USD), not EUR. So there are no '
            "EUR-denominated invoices in the store.",
        )

    def test_refusal_false_requires_no_declination_marker(self, evaluate_mod):
        row = {"id": "x", "question": "q", "match": {"refusal": False}}
        assert evaluate_mod.score_question(row, "Invoice INV-2024-0847 totals 10,361.75.")
        assert not evaluate_mod.score_question(row, "No record of that one.")

    def test_none_and_refusal_compose(self, evaluate_mod):
        row = {"id": "x", "question": "q", "match": {"none": ["999,999.99"], "refusal": True}}
        # a clean refusal:
        assert evaluate_mod.score_question(row, "I don't have a record of any such total.")
        # a refusal that hedges with a fabricated number — the 'none' guard fires:
        assert not evaluate_mod.score_question(row, "I couldn't find it, but 999,999.99 might be right?")
        # a non-refusal without the number — the 'refusal' check fires:
        assert not evaluate_mod.score_question(row, "It was a normal month.")

    def test_any_and_all_must_both_hold(self, evaluate_mod):
        row = {
            "id": "x",
            "question": "q",
            "match": {"any": ["Murphy King"], "all": [["142,016.88", "142016.88"]]},
        }
        assert evaluate_mod.score_question(row, "Murphy King — 142,016.88")
        assert not evaluate_mod.score_question(row, "Murphy King, amount unknown")  # 'all' fails
        assert not evaluate_mod.score_question(row, "Total: 142,016.88")  # 'any' fails


class TestMain:
    @staticmethod
    def _fake_run_variant(evaluate_mod, monkeypatch, matched_for: set[str]):
        def fake_run_variant(label, rows, limit, experiment="ab-eval", skills_label=None, rails_enabled=False):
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

        def flaky_run_variant(label, rows, limit, experiment="ab-eval", skills_label=None, rails_enabled=False):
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

    def test_report_prints_a_grounded_line_only_for_scored_rows(
        self, evaluate_mod, capsys, monkeypatch, sample_dataset
    ):
        """P5: a row carrying the grounded verdict gets a per-label
        ``N/M grounded`` line; rows WITHOUT the key (pre-P5 result shapes)
        must not crash the report nor print one — the matched lines stay
        byte-identical to the pre-P5 output."""

        def fake_run_variant(label, rows, limit, **kwargs):
            selected = rows if limit is None else rows[:limit]
            results = [
                {
                    "id": r["id"],
                    "question": r["question"],
                    "answer": "see the trace",
                    "matched": True,
                }
                for r in selected
            ]
            if label == "production":  # 1/2 grounded; testing rows carry no key
                for row in results:
                    row["grounded"] = row["id"] != "q2"
            return results, []

        monkeypatch.setattr(evaluate_mod, "run_variant", fake_run_variant)

        rc = evaluate_mod.main(["--dataset", str(sample_dataset)])

        out = capsys.readouterr().out
        assert rc == 0
        assert "production: 2/2 matched" in out
        assert "production: 1/2 grounded" in out
        assert "testing: 2/2 matched" in out
        assert "testing: 0/2 grounded" not in out, "unscored rows must print no grounded line"

    def test_qids_filters_the_run_to_the_requested_rows(
        self, evaluate_mod, capsys, monkeypatch, sample_dataset
    ):
        seen = {}

        def capturing(label, rows, limit, **kwargs):
            seen[label] = [r["id"] for r in rows]
            return [
                {
                    "id": r["id"],
                    "question": r["question"],
                    "answer": "x",
                    "matched": True,
                }
                for r in rows
            ], []

        monkeypatch.setattr(evaluate_mod, "run_variant", capturing)

        rc = evaluate_mod.main(
            ["--dataset", str(sample_dataset), "--qids", "q2"]
        )

        out = capsys.readouterr().out
        assert rc == 0
        assert seen == {"production": ["q2"], "testing": ["q2"]}
        assert "1 gold question(s)" in out

    def test_qids_with_an_unknown_id_is_a_usage_error_and_names_it(
        self, evaluate_mod, capsys, sample_dataset
    ):
        rc = evaluate_mod.main(
            ["--dataset", str(sample_dataset), "--qids", "q1", "ghost"]
        )
        captured = capsys.readouterr()
        assert rc == 2
        assert "unknown question id(s): ghost" in captured.err


def test_committed_baseline_is_in_sync_with_the_gold_dataset():
    """Drift guard: a pin and a dataset that don't agree fail every run.

    The repo's committed pin (tests/production_baseline.json) must name
    exactly the ids of tests/ab_dataset.jsonl. Checked against the real
    files, not the autouse-redirected module default.
    """
    root = Path(__file__).resolve().parent
    pin = json.loads((root / "production_baseline.json").read_text(encoding="utf-8"))
    assert isinstance(pin, list) and pin
    dataset_ids = [
        json.loads(line)["id"]
        for line in (root / "ab_dataset.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert list(pin) == dataset_ids, (
        "tests/production_baseline.json and tests/ab_dataset.jsonl drifted — "
        "re-pin the gate (see evaluate.py docstring) after any dataset change"
    )


def test_committed_gold_dataset_has_the_required_shape():
    """P2-3: the rebuilt gold set stays structurally sound at the repo level.

    Checked against the real files: at least 50 rows, unique ids, and every
    row carrying one of the four accepted match keys (with ``refusal``
    strictly a bool). A damaged dataset fails fast in CI instead of in the
    middle of a live run.
    """
    root = Path(__file__).resolve().parent
    rows = [
        json.loads(line)
        for line in (root / "ab_dataset.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert len(rows) >= 50
    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids)), "duplicate gold question ids"
    for row in rows:
        assert row.get("id") and row.get("question")
        match = row["match"]
        assert any(key in match for key in ("any", "none", "all", "refusal"))
        if "refusal" in match:
            assert isinstance(match["refusal"], bool)


class TestBaselineGate:
    """P2-2: the production run must still pass every pinned qid."""

    def test_regressed_qid_fails_the_run_and_names_it(
        self, evaluate_mod, monkeypatch, sample_dataset, tmp_path, capsys
    ):
        pin = tmp_path / "pin.json"
        pin.write_text(json.dumps(["q1", "q2"]), encoding="utf-8")

        def fake_run_variant(label, rows, limit, **kwargs):
            results = [
                {
                    "id": r["id"],
                    "question": r["question"],
                    "answer": "x",
                    # testing answers everything; production misses q2:
                    "matched": label != "production" or r["id"] == "q1",
                }
                for r in rows
            ]
            return results, []

        monkeypatch.setattr(evaluate_mod, "run_variant", fake_run_variant)
        rc = evaluate_mod.main(
            ["--dataset", str(sample_dataset), "--baseline", str(pin)]
        )

        captured = capsys.readouterr()
        assert rc == 1
        assert "baseline gate FAILED" in captured.err
        assert "q2" in captured.err
        assert "regressed" in captured.err
        # the report still landed on stdout — the failure is additive:
        assert "production: 1/2 matched" in captured.out

    def test_corrupt_baseline_pin_fails_closed(
        self, evaluate_mod, monkeypatch, sample_dataset, tmp_path, capsys
    ):
        pin = tmp_path / "broken.json"
        pin.write_text("this is not json", encoding="utf-8")

        rc = evaluate_mod.main(
            ["--dataset", str(sample_dataset), "--baseline", str(pin)]
        )

        captured = capsys.readouterr()
        assert rc == 1
        assert "baseline gate FAILED" in captured.err
        assert "not valid JSON" in captured.err

    def test_pin_that_is_not_a_list_fails_closed(self, evaluate_mod, monkeypatch, sample_dataset, tmp_path, capsys):
        pin = tmp_path / "wrong-shape.json"
        pin.write_text(json.dumps({"qids": ["q1"]}), encoding="utf-8")

        rc = evaluate_mod.main(
            ["--dataset", str(sample_dataset), "--baseline", str(pin)]
        )

        captured = capsys.readouterr()
        assert rc == 1
        assert "JSON list of question-id strings" in captured.err

    def test_pinned_qid_missing_from_the_dataset_fails_and_names_it(
        self, evaluate_mod, monkeypatch, sample_dataset, tmp_path, capsys
    ):
        pin = tmp_path / "stale.json"
        pin.write_text(json.dumps(["q1", "ghost"]), encoding="utf-8")

        def fake_run_variant(label, rows, limit, **kwargs):
            return [
                {
                    "id": r["id"],
                    "question": r["question"],
                    "answer": "x",
                    "matched": True,
                }
                for r in rows
            ], []

        monkeypatch.setattr(evaluate_mod, "run_variant", fake_run_variant)
        rc = evaluate_mod.main(
            ["--dataset", str(sample_dataset), "--baseline", str(pin)]
        )

        captured = capsys.readouterr()
        assert rc == 1
        assert "ghost" in captured.err
        assert "pinned but not in the production run" in captured.err

    def test_missing_explicit_baseline_is_a_usage_error(
        self, evaluate_mod, capsys, sample_dataset, tmp_path
    ):
        rc = evaluate_mod.main(
            ["--dataset", str(sample_dataset), "--baseline", str(tmp_path / "nope.json")]
        )
        captured = capsys.readouterr()
        assert rc == 2
        assert "baseline not found" in captured.err

    def test_baseline_and_no_baseline_are_mutually_exclusive(
        self, evaluate_mod, capsys, sample_dataset, tmp_path
    ):
        rc = evaluate_mod.main(
            [
                "--dataset",
                str(sample_dataset),
                "--baseline",
                str(tmp_path / "pin.json"),
                "--no-baseline",
            ]
        )
        captured = capsys.readouterr()
        assert rc == 2
        assert "mutually exclusive" in captured.err

    def test_qids_limited_run_skips_the_gate_with_a_note(
        self, evaluate_mod, monkeypatch, sample_dataset, tmp_path, capsys
    ):
        pin = tmp_path / "pin.json"
        pin.write_text(json.dumps(["q1", "q2"]), encoding="utf-8")

        def fake_run_variant(label, rows, limit, **kwargs):
            return [
                {
                    "id": r["id"],
                    "question": r["question"],
                    "answer": "x",
                    "matched": True,
                }
                for r in rows
            ], []

        monkeypatch.setattr(evaluate_mod, "run_variant", fake_run_variant)
        rc = evaluate_mod.main(
            ["--dataset", str(sample_dataset), "--baseline", str(pin), "--qids", "q1"]
        )

        captured = capsys.readouterr()
        assert rc == 0
        assert "baseline gate skipped" in captured.err
        assert "--qids" in captured.err

    def test_end_to_end_gate_pass_and_fail_through_real_run_variant(
        self, evaluate_mod, monkeypatch, sample_dataset, tmp_path, capsys
    ):
        """The last untested glue: main -> run_variant -> agent.chat (faked).

        No run_variant fake — proves the rails/cfg plumbing and the gate
        share one run.
        """
        import rag_for_invoices.agent as agent_mod

        # answers keyed by the fixture's question texts (see sample_dataset):
        good = {
            "How many boxes did we order?": "We ordered 99 boxes.",
            "Who billed 5.00 to Acme?": "Acme was billed 5.00.",
        }
        answers = dict(good)

        def fake_chat(question, **_):
            return answers[question]

        monkeypatch.setattr(agent_mod, "chat", fake_chat)
        # rails are off in the eval-harness cfg anyway; pin the gate to be
        # doubly sure no test drags in a real nemoguardrails import:
        monkeypatch.setattr(
            agent_mod, "check_query", lambda question, **_: ("allowed", None, None)
        )
        monkeypatch.setattr(
            agent_mod, "check_output", lambda answer, **_: ("allowed", None)
        )

        pin = tmp_path / "pin.json"
        pin.write_text(json.dumps(["q1", "q2"]), encoding="utf-8")

        # 1) everything matches -> gate green:
        rc = evaluate_mod.main(
            ["--dataset", str(sample_dataset), "--baseline", str(pin)]
        )
        captured = capsys.readouterr()
        assert rc == 0, captured.out + captured.err

        # 2) regress q2 (wrong vendor) -> gate names it, rc 1, report kept:
        answers["Who billed 5.00 to Acme?"] = "Someone billed about five."
        rc = evaluate_mod.main(
            ["--dataset", str(sample_dataset), "--baseline", str(pin)]
        )
        captured = capsys.readouterr()
        assert rc == 1
        assert "baseline gate FAILED" in captured.err
        assert "q2" in captured.err
        assert "regressed" in captured.err
        assert "production: 1/2 matched" in captured.out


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


class TestAbMetricsTable:
    """The AB_LOG retrieval-metrics table (evaluate.py ``_write_ab_metrics_table``)."""

    @staticmethod
    def _line(ts, **over):
        line = {
            "ts": ts,
            "kind": "retrieval_confidence",
            "source": "bm25",
            "top1_confidence": 0.5,
            "hit_count": 2,
            "avg_confidence": 0.4,
            "min_confidence": 0.2,
            "above_cutoff_count": 1,
            "qid": "q1",
            "variant": "production",
        }
        line.update(over)
        return line

    @staticmethod
    def _table_rows(ab_log):
        """Data rows of the markdown table, split into stripped cells."""
        rows = []
        for line in ab_log.read_text(encoding="utf-8").splitlines():
            if line.startswith("| ") and not line.startswith("| ts "):
                rows.append([cell.strip() for cell in line.split("|")[1:-1]])
        return rows

    def test_table_has_one_row_per_variant_and_question(
        self, evaluate_mod, event_log, ab_log
    ):
        from datetime import datetime, timedelta, timezone

        run_started = datetime.now(timezone.utc)
        now = run_started.isoformat()
        stale = (run_started - timedelta(seconds=10)).isoformat()
        lines = [
            self._line(now, top1_confidence=0.8, hit_count=3,
                       avg_confidence=0.7, min_confidence=0.5, above_cutoff_count=2),
            self._line(now, top1_confidence=0.6, hit_count=1,
                       avg_confidence=0.4, min_confidence=0.3, above_cutoff_count=0),
            self._line(now, source="vector_search", top1_confidence=0.9, hit_count=5,
                       avg_confidence=0.8, min_confidence=0.6, above_cutoff_count=0),
            # Rows that must NOT reach the table — stale stamp, no variant,
            # qid outside the gold set:
            self._line(stale, variant="testing", qid="q2"),
            self._line(now, variant=None),
            self._line(now, qid="q-unknown"),
        ]
        with event_log.open("a", encoding="utf-8") as fh:
            for line in lines:
                fh.write(json.dumps(line) + "\n")

        rows = [{"id": "q1"}, {"id": "q2"}]
        evaluate_mod._write_ab_metrics_table(
            ["production", "testing"], rows, run_started, rails_on=False
        )

        text = ab_log.read_text(encoding="utf-8")
        assert "order: production, testing" in text
        assert "rails: off" in text
        assert "q-unknown" not in text

        table = self._table_rows(ab_log)
        # One row per (variant, gold question) — unrun combos render as zeros,
        # never as missing rows.
        assert len(table) == 4
        by_key = {(r[1], r[2]): r for r in table}
        prod_q1 = by_key[("production", "q1")]
        # Cells: ts, variant, qid, then bm25 calls/hits/best/avg/min/above,
        # then vector calls/hits/best/avg/min.
        assert prod_q1[3] == "2"        # bm25 calls
        assert prod_q1[4] == "4"        # bm25 hits
        assert prod_q1[5] == "0.800"   # bm25 best top-1
        assert prod_q1[6] == "0.625"   # hit-weighted avg: (0.7*3 + 0.4*1)/4
        assert prod_q1[7] == "0.300"   # bm25 lowest confidence
        assert prod_q1[8] == "2"        # bm25 above-cutoff count
        assert prod_q1[9] == "1"        # vector calls
        assert prod_q1[10] == "5"       # vector hits
        assert prod_q1[11] == "0.900"  # vector best top-1
        assert prod_q1[13] == "0.600"  # vector lowest confidence
        assert by_key[("testing", "q2")][3] == "0"
        assert by_key[("production", "q2")][3] == "0"
        assert "- production: bm25 top-1 mean 0.700" in text

    def test_writer_failure_warns_but_never_raises(
        self, evaluate_mod, tmp_path, capsys, monkeypatch
    ):
        from datetime import datetime, timezone

        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory", encoding="utf-8")
        monkeypatch.setenv("RAG_AB_LOG", str(blocker / "AB_LOG.md"))

        # WHEN the log path is unwritable:
        evaluate_mod._write_ab_metrics_table(
            ["production"], [{"id": "q1"}], datetime.now(timezone.utc), rails_on=False
        )

        # THEN the failure is a warning, never an exception — a log hiccup
        # must not change the eval's exit code:
        assert "AB_LOG metrics table not written" in capsys.readouterr().err

    def test_run_variant_pins_search_context_per_question_and_resets(
        self, evaluate_mod, monkeypatch, sample_dataset
    ):
        from rag_for_invoices import agent, observability

        seen = []

        def fake_chat(question, **kwargs):
            seen.append(observability.get_search_context())
            return "no"

        monkeypatch.setattr(agent, "chat", fake_chat)
        rows = evaluate_mod.load_dataset(sample_dataset)

        # WHEN the harness runs the gold questions:
        results, errors = evaluate_mod.run_variant("production", rows, None)

        # THEN every question was attributed to its own qid + variant, and the
        # pin is cleared afterwards so live-chat serves stay unattributed:
        assert errors == []
        assert seen == [{"qid": r["id"], "variant": "production"} for r in rows]
        assert observability.get_search_context() == {"qid": None, "variant": None}
