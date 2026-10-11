# WO-DREAM — Dream-loop consolidation measurement

Source: Karpathy lens A #11 ("No test-time learning"): the model's parameters
freeze after training; our ledger + dream loop is claimed to be the test-time
learning substrate. If we can't measure the dream loop's effect, we can't claim
it works.

## What this measures

An A/B retrieval experiment over 2026-10-09 (a day whose nightly dream already
ran), using the real `gm` retriever (`../graph-memory/gm`) as the system under
test:

- **Corpus RAW** — the unconsolidated day log only (`~/memory/2026-10-09.md`):
  the world in which no dream loop ran.
- **Corpus CONSOLIDATED** — the dream loop's products only (dream file,
  `MEMORY.md`, `ALIGNMENT_SYNTHESIS.md`): the world in which the loop ran,
  raw log excluded.
- **Probes** — 31 consolidation-worthy facts (standing orders, directives,
  decisions, durable corrections), selected by a MECHANICAL rule before any
  consolidated artifact was inspected: every 3rd line in file order matching
  `/standing (order|preference|delegation|posture)|directive|UPDATE
  (replacing|correcting)|explicitly ordered/` in the day log. Same query and
  same verbatim answer substring against both corpora.
- **Success** — deterministic: the answer substring appears in the returned
  chunk text (case-insensitive). No LLM judge (per lens A #5: LLM judges are
  gameable; final gates are non-gameable or they aren't gates).

## Pre-registered decision rule

- **C1** "consolidation preserves next-day answerability at parity with the raw
  log": `cons_recall@1 >= raw_recall@1` → HOLDS (proven at proxy level),
  else FAILS (disproven at proxy level).
- **C2** "consolidated memory improves next-day task success": UNKNOWN —
  a recall proxy is not a task. See instrumentation below.

Corpus files are snapshotted at run start (`snapshots/<UTC>/` + MANIFEST.txt
with byte counts and FNV-1a hashes) because MEMORY.md is mutated live by other
agents. Per-query hash-chained receipts land in `results/receipts-<corpus>.jsonl`
via `gm::write_receipt`.

## What would be needed to measure C2 (task success)

Current instrumentation cannot run it. Requirements:

1. **A task benchmark**: N routine next-day tasks with deterministic,
   machine-checkable outcomes (e.g. "was the CAPTCHA preference honored in
   the browser task?", "did the agent cite the current registry numbers?").
   Today no such task log exists — task success is not recorded anywhere.
2. **An A/B harness**: run the same task twice — once with the consolidated
   artifacts injected (status quo), once with them withheld (ablation:
   MEMORY.md/synthesis replaced by stubs, raw log available only via
   retrieval). Withheld-condition runs need a flag day, since the injection
   is currently unconditional.
3. **Outcome recording**: append-only task-outcome ledger (task id, condition,
   outcome, evidence). Without (1)–(3), "next-day task success" is not a
   measurable quantity — only the recall proxy is.

## Reproducibility

`cargo run` — snapshots, builds both indices, runs 62 queries, writes
`results/summary-<UTC>.json` and prints the table. Chunking/date logic mirrors
`gm`'s private internals (marked MIRROR in `main.rs`); `rank`, `tokenize`,
`recency_weight`, `write_receipt` are called from the `gm` crate itself.
