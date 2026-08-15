# Client brief — Meridian Capital

> A requirements document, written from the client's side. Every requirement below
> is testable, and the acceptance criteria in §6 are what the benchmarks measure.

## 1. Who we are

Meridian Capital, a long-only equity manager with **$4.2B AUM**. Eight analysts
and three portfolio managers. We cover **62 US technology names**; each analyst
owns six to nine of them.

We are not a quant shop. We read filings, build models by hand, and publish
written memos that portfolio managers trade on. Every memo is archived for
compliance for seven years.

## 2. What the work looks like today

An analyst covering NVIDIA reads its 10-K (326 pages this year), the two prior
years for comparison, and the equivalent sections from four competitors. That is
before writing anything.

The questions that consume the day are not exotic:

- *Has NVIDIA's language on China export controls changed since FY2024?*
- *Which of our covered names disclose customer concentration above 10%?*
- *What does AMD say about inventory provisions, and how does it compare to Intel?*
- *Did anyone in the group add a new risk factor this cycle?*

Earnings season is the crunch: twelve of our names file within about three weeks.
An analyst estimates **4–6 hours per name** on filing review alone, most of it
spent finding the paragraph rather than thinking about it. Across the desk that
is roughly **400 analyst-hours a quarter** of skimming.

## 3. Why we are not simply buying a vendor

We ran a procurement exercise. AlphaSense quoted us in the region of **$15k per
seat per year** — around **$120k annually** for the desk, in line with the market
average for our size. Hebbia and Rogo were comparable.

We did not proceed, for three reasons in order of weight:

1. **Our own documents are the point.** Half of what we want searched is
   internal: prior memos, model assumption notes, and our own call summaries.
   Vendors index the public corpus; the value for us is in joining that to
   material only we hold. We cannot upload it, which brings us to (2).

2. **Query patterns are the thesis.** What an analyst searches for reveals the
   position before it is taken. "China export exposure across our semiconductor
   holdings" is a leak if it is sent to a third party. Our compliance officer
   will not sign off on outbound queries, whatever the DPA says.

3. **Cost, at our size.** $120k a year is a meaningful line item for a boutique.
   It is worth paying if the tool does the job; it is not worth paying for the
   public half of the job while the private half stays manual.

## 4. What we want built

A question-answering service over our filing corpus, callable from our internal
research tooling.

### Functional requirements

| # | Requirement |
|---|---|
| **FR-1** | Answer a natural-language question over the filing corpus. |
| **FR-2** | Attribute every factual claim to a specific company, filing and section. |
| **FR-3** | Return an answer of "not stated in the filings" when the corpus does not support one, rather than a plausible construction. |
| **FR-4** | Restrict answers to a named company when the question names one. |
| **FR-5** | Restrict answers to a fiscal period when the question names one. |
| **FR-6** | Return the source passages alongside the answer, so the analyst can read them without leaving the tool. |
| **FR-7** | Re-index a newly filed document without rebuilding the corpus. |

### Non-functional requirements

| # | Requirement | Why |
|---|---|---|
| **NFR-1** | p95 end-to-end latency **under 2 seconds**. | It is used mid-sentence while drafting. A tool that interrupts the writing gets abandoned — we have watched this happen with two previous internal tools. |
| **NFR-2** | Document content and **queries must not leave our infrastructure** during indexing or retrieval. | §3.2. The final answer may use an approved model vendor under our existing agreement. |
| **NFR-3** | Marginal cost **under $0.02 per question**. | We expect 200–400 questions a day across the desk at peak. |
| **NFR-4** | Runs on a single machine we already own. | We have no platform team. Whatever you build, one analyst-engineer must be able to restart it. |
| **NFR-5** | Deterministic, reproducible indexing. | Compliance may ask us to reconstruct what the system saw on the day a memo was written. |

## 5. The data we will hand over

**Phase 1 — the pilot, and what this build covers**

- SEC 10-K filings for our covered universe, fiscal years 2023–2026.
- Public domain, retrieved from EDGAR.
- Roughly 40 documents, each 100–400 pages, delivered as filed HTML.
- Each carries structured metadata we already hold: ticker, CIK, form type,
  filing date, fiscal year.

**Phase 2 — not in this scope, but do not design it out**

- 10-Qs and 8-Ks (same shape, higher volume).
- Our internal memos and call notes (no reliable metadata; free-form; this is
  where the vendor tools cannot follow us).

The Phase 2 note matters: whatever you build must not assume every document
arrives with clean metadata attached.

## 6. How we will judge it

We will hand you a set of questions with known answers. Acceptance is measured,
not demonstrated.

| # | Criterion | Target |
|---|---|---|
| **AC-1** | Correct source document retrieved in the top 5 | ≥ 80% |
| **AC-2** | Claims attributed to the wrong company | **0** in the evaluation set |
| **AC-3** | Citations that resolve to a passage supporting the claim | ≥ 95% |
| **AC-4** | Questions with no answer in the corpus that are correctly refused | ≥ 90% |
| **AC-5** | p95 latency | < 2s |
| **AC-6** | Cost per question | < $0.02 |

**AC-2 is the one that matters.** A memo attributing Intel's disclosure to AMD
reaches a client, and then a regulator. We would rather the system answer fewer
questions than answer one that way.

## 7. Explicitly out of scope

- Numeric extraction into models. We are not asking it to populate a spreadsheet.
- Charting, screening, or portfolio analytics.
- Anything that writes the memo. It finds and cites; the analyst writes.
- Multi-user access control. Eight analysts, one trust boundary, for now.

---

## How these requirements decide the architecture

Each constraint eliminates an option. That is the design record.

| Requirement | Forces | Eliminates | Measured here |
|---|---|---|---|
| AC-2 — no cross-company attribution | chunks that carry their own company and period; metadata filtering | plain semantic search | 0.307 → 0.805 nDCG@5 |
| FR-2, AC-3 — verifiable citations | numbered sources, markers resolved back to chunks | free-form generation |  |
| FR-3, AC-4 — refuse when unsupported | grounded prompt with an explicit refusal path | helpfulness-optimised prompting |  |
| FR-5 — as-of correctness | fiscal-year metadata filter | an index with no time dimension |  |
| NFR-1 — under 2 seconds | dense retrieval, no cross-encoder | reranking | 0.716 @ 56ms vs 0.732 @ 15.7s |
| NFR-2 — queries stay local | on-device embeddings, self-hosted store | hosted embedding APIs |  |
| NFR-4 — one machine, no platform team | embedded vector store, no cluster | anything needing orchestration |  |
| Phase 2 — documents without metadata | enrichment that falls back to a model | metadata-only designs |  |

Three of these — AC-2, NFR-1 and NFR-2 — each independently remove a component
that a default RAG design would have shipped. The architecture is what survives
the requirements.
