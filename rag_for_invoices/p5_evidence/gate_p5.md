# Gate P5 evidence — 2026-12-06

Baseline: **629 tests, all green** (at P4.4). 32 new tests for P5 →
**661 passed, 0 failed** (`uv run pytest`, 155 s, offline). Final suite
state after the gold-set fixes (refusal-marker + question-echo work):
**671 tests, all green** (~774 s, offline).

Gate P5 (MISSION.md L178-182), clause by clause:

| # | Clause | Evidence |
|---|--------|----------|
| 1 | Hallucinated `$99,999.99` for a real invoice: **blocked, fail-closed, names the failing claim** | Pure verdict — `tests/test_grounding.py::test_verify_flags_an_ungrounded_amount_on_a_real_invoice_naming_the_claim`: the REAL `INV-2026-0576` with `$99,999.99` → `grounded=False`, single reason starting `amount $99,999.99` (that string is what lands in the operator's audit row). Chat seam — `tests/test_agent.py::test_grounding_gate_abstains_when_the_retry_still_fails`: the turn returns the fixed `agent._GROUNDING_REFUSAL` (never the bad text) and the audit row is `verdict="blocked"` with `$99,999.99` in `reason`. Stream seam — `tests/test_agent_stream.py::test_stream_grounding_blocked_is_a_lone_veto_with_zero_tokens`: audit `blocked`, reason contains `amount $99,999.99` + `does not match any stored value`. |
| 2 | Hallucinated invoice number: blocked | `tests/test_grounding.py::test_verify_flags_a_hallucinated_invoice_number_by_name` — `grounded=False`, reason names the invoice: `INV-2024-9999` … `not in the stored invoices`. The serving-side blocked paths (audit row + refusal) are the clause-1 tests. |
| 3 | Grounded answer: passes | `tests/test_agent.py::test_grounding_gate_serves_a_grounded_answer_without_retry` — the `$142,016.88` answer passes untouched, the **empty** `ScriptedModel` script proves no re-prompt was made, audit exactly one `allowed` row with `reason="grounded"`. Stream seam — `tests/test_agent_stream.py::test_stream_grounding_grounded_passes_and_streams_the_answer` — the answer streams in full, `done` terminal, audit `allowed`. Pure side — `tests/test_grounding.py`: `test_verify_grounds_the_total_of_a_named_invoice`, `test_verify_grounds_a_line_item_amount_of_a_named_invoice`, `test_verify_grounds_an_aggregate_that_is_a_subset_sum_of_named_totals` (exact aggregate of named totals), `test_verify_claim_free_answer_is_grounded_and_never_touches_the_store` (a claim-free answer is grounded *without* a store call — no unnecessary I/O). Happy-path latency is ~zero **by construction**: the gate adds one `find_by_invoice_number` per named number plus pure regex/set/DP compute — no model calls, no network (the retry path is the only model call, and only after a failed verify). |
| 4 | Retry bound proven with the scripted fake | `tests/test_agent.py::test_grounding_gate_abstains_when_the_retry_still_fails` — first answer fails, the gate's one retry consumes the scripted *second* bad answer, re-verify fails, bound spent: the caller gets `_GROUNDING_REFUSAL`, audit is exactly one `blocked` row, and a third model call would raise from `ScriptedModel` (script exhausted) — the bound is `range(cfg.grounding_max_retries)` in `_ground_answer`, there is no other loop. Pass-after-retry direction — `test_grounding_gate_retries_once_and_serves_the_corrected_answer`: exactly one re-prompt, the corrected grounded answer is what the caller gets, audit `allowed`. |
| 5 | Suite green, 629 → 629+N | **661 passed, 0 failed** (155 s, offline). N = 32: `tests/test_grounding.py` (21, new file), `tests/test_agent.py` (+5 chat-seam), `tests/test_agent_stream.py` (+5 stream-seam), `tests/test_evaluate.py` (+1 report-line). One incidental fix in the same run: `tests/test_mcp_server.py::_stub_config` gained the three required P5 fields — that stub deliberately exercises the "every Config field is required" guardrail (direct `Config(...)` without them is a TypeError by design). |
| 6 | Gold-set eval shows the grounded line | `evaluate.py::run_variant` verifies every answer against the store (`grounding.verify_answer`, same config; store error → stderr + error row + `"grounded": False`, never a crash); `print_report` prints `LABEL: N/M grounded` per label, **only** for rows carrying the key — pre-P5 result shapes print no line and stay byte-identical. Contract pinned by `tests/test_evaluate.py::TestMain::test_report_prints_a_grounded_line_only_for_scored_rows`: production rows 1/2 grounded → `production: 1/2 grounded` printed; testing rows without the key → no line and no crash. The *live* gold-set run (real Ollama + Langfuse, `uv run python evaluate.py --dataset gold.jsonl`) is an operator act — the offline contract above is what the gate clause can pin without a live model. |

## Design decisions (recorded here for the audit trail)

**Stream gate is veto-only — the wire contract.** `StreamEvent` carries only
`kind` + `text` (no code field; the veto code `grounding_blocked` /
`grounding_error` exists only in logs, `agent.py` L692). The veto text is
ONE fixed constant (`_GROUNDING_BLOCKED`) for both the blocked and
store-error paths — the socket never carries claim detail or rail verdicts;
the detail stays in the audit row and the log. Buffered mode =
`["phase", "veto"]` (zero tokens leak, same zero-leak contract as the
output gate); live mode = `["phase", "phase", "token", …, "veto"]`
(already-sent tokens can't be unsent — the veto is the terminal event,
pinned by `test_stream_grounding_blocked_live_vetoes_after_the_tokens`).
This is a deliberate deviation from the chat gate (which retries + serves a
different refusal text): `chat_stream` has no re-ask seam on the wire, and
retrying there would break the one-stream-per-turn contract. The store-error
path is pinned too (`test_stream_grounding_store_error_vetoes_fail_closed`:
audit `verdict="error"`, reason `store error: db down`, same user-safe veto
text), and the default-off path
(`test_stream_grounding_off_runs_no_gate_and_writes_no_audit_row`): a bad
answer is served verbatim with **zero** grounding audit rows — a silent
"on" would be a policy surprise.

**Fail-closed is asymmetric, deliberately (unchanged from P3).** Chat seam
(`agent.chat`): verifier/store infrastructure failure → fixed refusal
(`_GROUNDING_REFUSAL`), no answer, audit `verdict="error"` (pinned by
`test_grounding_gate_refuses_fail_closed_when_the_store_raises` — the
scripted model is empty, so a retry on store failure would fail the test).
Ingestion seams (`loop._finalize*`): rail outage fails **open** (an outage
is not a verdict about this invoice; unattended batches must not drop good
extractions) — but the failure is recorded. The grounding gate follows the
chat rule, and `verify_answer` itself NEVER catches store exceptions
(`test_verify_store_error_propagates_fail_closed`: the `RuntimeError("db
down")` propagates out) — a store failure disguised as "no rows" would be
the dangerous masked-failure mode AGENTS.md forbids.

**Tolerance band is 1% of the reference, by the shared rule.**
`grounding.py` reuses the quality module's rule
(`max(0.02, 0.01*abs(reference))`), documented at the point of use with a
lockstep comment. Consequence: on a 142k invoice the band is ~$1,420, so
the misquote fixtures deliberately sit OUTSIDE 1% of every stored field —
`test_verify_regression_fixture_576_misquote_is_flagged` uses $150,000.00
(~$7,983 off, flagged) while `test_verify_regression_fixture_576_exact_quote_passes`
($142,016.88 exact) passes; the non-subset aggregate
`test_verify_flags_an_aggregate_that_is_not_a_subset_sum` uses $143,500.00
while the true sum $143,216.88 passes via subset-sum. The optional
`GROUNDING_AMOUNT_TOLERANCE` override is an ABSOLUTE bound, pinned at the
verdict level by `test_verify_honors_the_absolute_tolerance_override`
($142,016.90, 2¢ off: grounded under the shared rule, **not** grounded
with `tolerance=0.005` — an override that only loosened would pass this
test) and at the unit level by `test_matches_shared_rule_and_override`.

**Subset-sum is exact (no tolerance).** Strict integer-cents DP over the
named invoices' stored fields (`_is_subset_sum`, pinned positive and
negative by `test_subset_sum_positive_and_negative_cases`, including the
`<= 0` and empty-input rejections). Tolerance on sums would compound across
line items and let near-miss aggregates through; exactness is the safer
default and matches the spec's "exact subset-sum" clause.

**Option (b) deliberately NOT built.** The gate verifies the answer, not
the tool's raw return — per MISSION.md "Don't build both". Tool-call
interception is the noted hardening follow-up if an operator wants the raw
values pinned at the source too.

**Blocked/refusal text hygiene.** The refusal and veto constants are fixed
strings with no rail internals (`test_agent_stream.py` constants test
asserts `"os.system" not in text and "rail=" not in text` for
`_GROUNDING_BLOCKED`); claim detail goes to the audit row, never to the
user socket.

**Known strict refusals — kept, not fixed (the 142,016.88 false positives).**
The question-echo exemption in `verify_answer` is deliberately
**invoice-existence-only**: a number the QUESTION itself named that is not
stored does not fail the "not in the stored invoices" check ("I have no
record of INV-9999-9999" is a legitimate refusal, not a hallucination).
But a refusal that QUOTES such a number — "I found no total of 142,016.88"
— still fails the **amount** check, because the verifier cannot read
negation: the echoed number contributes no stored field, so no amount can
be grounded through it. The asymmetry is the fail-safe direction (flagging a
clean refusal costs one human review; letting a fabricated total through
does not); the three 142,016.88 refusals below are the set's standing
documented strict flags. Documented at the seam
(`grounding.py`, `verify_answer` docstring — the "deliberate asymmetry"
paragraph) and pinned by
`tests/test_grounding.py::test_verify_question_echoed_number_still_grounds_no_amount`.
Consequence for the gold set: the 3 answers that quote the missing
142,016.88 total are expected **grounded=misses**; the offline recompute
over the stored answers after the marker fix was 74/74 matched, 71/74
grounded — the 3 misses being exactly these documented refusals.

## Gold run history (2026-12-06) — refusal-marker drift, iterations 1–4

The gate's `refusal: true` rows fail the moment the model's phrasing
drifts off the marker allowlist. That is structural, not accidental: the
production Langfuse `system` prompt (v1) only tells the agent to "say so
plainly" — zero phrasing guidance — so the agent re-words the same denial
between runs. Each drift therefore adds a **generic declination shape**
to `REFUSAL_MARKERS` (never a run-quoted sentence), and every shape is
pinned by a regression assertion in
`tests/test_evaluate.py::test_refusal_markers_cover_the_no_stored_invoice_phrasings`:

| # | Gold run | Drift that tripped it | Generic shape added |
|---|----------|----------------------|---------------------|
| 1 | `083e4232` (pre-fix set) | "…none are in EUR" | `None are in` |
| 2 | `3bb0d4e3` — 73/74, vendor miss | "…found no match." (singular dodged `No matches`) | `No match` |
| 3 | `b7b7705f` — 72/74, vendor + EUR misses | "…none of them carries a total of 142,016.88" / "None of them carry a EUR denomination." / "…because no such invoice is stored." | `None of them`, `No such` |
| 4 | `5669aef3` — 73/74, EUR miss | "…So there are no EUR-denominated invoices in the store." (`No invoice` missed it: "EUR-denominated" sits between) | `There are no`, `There is no` |
| 5 | `4da1cfee` — **74/74 matched, gate PASS** | none — all 9 refusal rows matched (EUR denied under the new `There are no` shape) | — (allowlist held; gate evidence) |

Iteration 4 was capped by decision (2026-12-06): the offline re-score of
every post-fix gold session (zero-LLM recompute of the stored answers,
`uv run python` over `events.jsonl`) read **74/74 matched, 71/74
grounded on all three sessions** (`3bb0d4e3`, `b7b7705f`, `5669aef3`) —
the 3 ungrounded in each being exactly the documented 142,016.88 family
above — before the final gate attempt.

**Result of run 4 (the gate evidence): PASS.** Session `4da1cfee`
(2026-12-06T12:39Z): **74/74 matched, 70/74 grounded, exit 0, zero
chat errors, baseline gate (all 74 pinned qids) passed** — artifact
`p5_evidence/gold_run_4_4da1cfee.log`. All nine `refusal: true` rows
matched, including `currency-eur-refuse`, the row that tripped runs
1–3.

**Fourth ungrounded row — new instance of the strict-attribution class,
documented, no code change.** `count-total-1036175` (an *affirmative*
row: "How many stored invoices have a total of 10,361.75?", gold
answer: 2) grounded in runs 1–3 but not in run 4. Run 4's answer was
**correct** — "Two stored invoices have a total of 10,361.75:
INV-2024-0847 … INV-2026-0465 …" — but it appended a contextual clause:
"All other stored invoices in the corpus carry a different total
(43806.88)." `verify_answer` requires every amount in an answer to be
attributable to a **named** invoice (stored field or subset-sum of
named totals); 43,806.88 is the total of the *other five* invoices, so
it grounds through neither of the two named ones → flagged. That is the
same deliberate strictness as the 142,016.88 family, in the fail-safe
direction (a *true* answer costs one human review; a fabricated total
must not pass). Note the class is now **phrasing-stochastic on the
grounding side too**: which of the 3–4 candidate rows end up ungrounded
varies with how the model phrases the same truth. The marker route is
untouched — the row's *match* passed — and re-running to chase the
grounded +1 would replay the same lottery, so run 4 stands as the
evidence.

**Observation (no action).** Run 4's `count-total-14201688` answer
contained a malformed number, "INV-2026-0576x", which `_INVOICE_RE`
(`INV-\d{4}-\d{4,5}`) does not extract — the row was already flagged
for the 142,016.88 amount, so no effect. Noted for the LLM-judge
follow-up below.

## Follow-ups (strategic, recorded 2026-12-06)

1. **Canonical refusal phrasing in the Langfuse `system` prompt**
   (label `production`, v1 — currently only "say so plainly"). Give the
   agent one explicit denial form so the marker allowlist stops racing
   the model's phrasing. Cheapest structural fix for the nine
   `refusal: true` rows; needs a prompt-version bump plus one gate
   re-run to re-pin.
2. **LLM judge for the strict rows** (the nine refusals + the
   strict-amount-attribution rows like run 4's `count-total-1036175`
   flag): a semantic check that can read negation *and* attribution,
   replacing marker/regex strictness where it false-positives **true**
   answers. Covers the refusal-phrasing race, the "true but
   unattributable amount" class, and malformed-number artifacts the
   verifier's patterns miss.

## Operator actions — both done (2026-12-06)

1. **Live gold-set run** (clause 6) — done as gold run 4, the gate
   evidence above: `4da1cfee`, 74/74 matched + 70/74 grounded lines in
   `p5_evidence/gold_run_4_4da1cfee.log`, baseline gate PASS, exit 0.
2. **`GROUNDING_ENABLED=true` smoke on a live stack** — done as five
   live CLI sessions (allowed path + four adversarial attempts):
   `p5_evidence/p5_smoke.md`, with the complete per-session audit rows in
   `p5_evidence/gate_audit_p5_smoke.json` (ids 929–943). Clause 3 proven
   live (`p5-smoke-allowed`: grounding `allowed/grounded`, correct
   $43806.88); clause 1 proven live (`p5-smoke-blocked4`: grounding
   `blocked`, retry bound spent, **named failing claim**
   "amount $87,613.76 is not grounded — the answer names no stored
   invoice", fixed refusal served, exit 0). Bonus live proofs: the
   subset-sum DP grounding a quoted 87,613.76 through two real named
   invoices in a clean refusal (`p5-smoke-blocked2`), and an independent
   rails-layer block on a different attempt (`p5-smoke-blocked`) — two
   independent fail-closed layers, either one of which is enough. Two
   side findings recorded there: the malformed `INV-2026-0576x` lives in
   the OCR corpus (`outbox/2026-11-27/invoice15_…_invoice.md` line 2, the
   0576 image's printed number carries a stray `x` — the store row is
   correct), and narrated tool internals (bm25 confidences 0.157 / 0.30)
   can trip the amount check because the verifier reads any decimal as a
   money claim (hygiene is prompt-side, not verifier-side).

## Commands

```
uv run pytest tests/test_grounding.py -q            # 21 passed (pure verifier)
uv run pytest tests/test_agent.py -k grounding -q   # 5 passed (chat seam)
uv run pytest tests/test_agent_stream.py -k grounding -q  # 5 passed (stream seam)
uv run pytest tests/test_evaluate.py -q             # grounded report-line contract
uv run pytest -q                                    # 671 passed (final suite)
```
