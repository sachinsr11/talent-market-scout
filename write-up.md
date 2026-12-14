# Talent Market Scout Agent — Write-up

**Live app:** https://talent-market-scout-joveo123.streamlit.app/

## Architecture

The agent is an explicit LangGraph `StateGraph` with a typed `State` (a `TypedDict`) that can be
explained field by field. Each step is a node that reads state and returns a partial update;
conditional edges make the routing decisions. I kept the graph explicit rather than using a
higher-level agent loop, because the task asks for a graph whose state, nodes and routing can be
walked through line by line.

Flow:

```
START -> intake -> recall_preferences -> clarify? -> plan_search -> approve_plan?
       -> fetch_postings -> broaden? -> analyze -> write_brief -> remember_preferences -> END
```

Two design choices worth calling out:

- **Numbers are computed in code, not by the LLM.** Median salary, quartiles, pay-disclosure
  share, top employers and posting counts are exact and trace back to real postings. The LLM does
  what it's good at: extracting skills (merging "Postgres"/"PostgreSQL") and writing the narrative
  brief. This keeps every number honest.
- **Skills are extracted in batches.** More than 40 postings are split so we stay inside the
  context window, then merged into ranked counts.

## Human-in-the-loop

- The `clarify` node is a single `interrupt(questions)` call. When the request is ambiguous
  ("Engineer, Texas") the graph pauses; `run.py` prints the questions and resumes with
  `Command(resume=answers)` on the same `thread_id`, so the `InMemorySaver` checkpointer restores
  state and the run continues from the same node. The guard `not is_clear and not
  clarification_answers` prevents an infinite loop.
- A second `approve_plan` pause (opt-in via `--approve-plan`) lets the user approve or edit the
  search plan before fetching — same `interrupt()` / `Command(resume=...)` pattern.

## Long-term memory

A persistent LangGraph `Store` (`SqliteStore` backing `.cache/store.db`) remembers the user's
currency preference. When the user requests a currency (e.g. `--currency USD`) it's saved; on the
next run, `recall_preferences` applies it automatically unless the user overrides it. The same
namespace could later hold more preferences.

## Failure modes (honest)

- **Structured output is not schema-enforced on Groq.** JSON-schema mode is more reliable than
  function calling, but a model can still occasionally return malformed output, so every call
  retries 2x and falls back to `GROQ_FALLBACK_MODEL` if set.
- **Adzuna descriptions are snippets**, so rare or implied skills can be missed.
- **Salary ambiguity.** `salary_is_predicted=1` postings are excluded from pay stats, and hourly
  jobs (uncommon in Adzuna) would be misread as annual.
- **Country/currency inference** from location is a heuristic and can be wrong for edge cases.
- **In-memory checkpointer** means a paused run can't survive a process restart (fine for the CLI
  and the deployed Streamlit app, but not for long-running sessions).

## What's next

Parallel batch analysis of >200 postings with LangGraph's `Send` API, and a durable
`SqliteSaver` checkpointer so paused runs survive a process restart. The Streamlit UI is already
deployed (link above); next I'd add a small evaluation set of hiring requests to test routing and
brief quality, and let the Store remember more preference types (e.g. remote/on-site).
