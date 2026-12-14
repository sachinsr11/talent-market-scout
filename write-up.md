# Talent Market Scout Agent — Write-up

## Architecture

The agent is an explicit LangGraph `StateGraph` with a typed `State` (a `TypedDict`). Each step is
a node that reads state and returns a partial update; conditional edges make the two routing
decisions. I kept the graph explicit rather than using a higher-level agent loop, because the task
asks for a graph whose state, nodes and routing can be explained field by field.

Flow: `intake -> clarify? -> plan_search -> fetch_postings -> broaden? -> analyze -> write_brief`.

Two design choices worth calling out:

- **Numbers are computed in code, not by the LLM.** Median salary, quartiles, pay-disclosure
  share, top employers and posting counts are exact and trace back to real postings. The LLM does
  what it's good at: extracting skills (merging "Postgres"/"PostgreSQL") and writing the narrative
  brief. This keeps every number honest.
- **Skills are extracted in batches.** If there are more than 40 postings they're split so we stay
  inside the context window, then merged.

## Human-in-the-loop

The `clarify` node is a single `interrupt(questions)` call. When the request is ambiguous
("Engineer, Texas") the graph pauses; `run.py` prints the questions and resumes with
`Command(resume=answers)` on the same `thread_id`, so the in-memory checkpointer restores state and
the run continues from the same node. The guard `not is_clear and not clarification_answers`
prevents an infinite loop: once answers exist the graph always proceeds.

## Failure modes (honest)

- **Structured output is not schema-enforced on Groq.** `with_structured_output` uses function
  calling, which returns valid JSON but the model can still occasionally miss a field; a retry
  is needed.
- **Adzuna descriptions are snippets**, so rare or implied skills can be missed.
- **Salary ambiguity.** `salary_is_predicted=1` postings are excluded from pay stats, but hourly
  jobs (uncommon in Adzuna) would be misread as annual.
- **Country/currency inference** from location is a heuristic and can be wrong for edge cases.
- **In-memory checkpointer** means a paused run can't survive a process restart.

## What's next

Parallel batch analysis (`Send`), a durable `SqliteSaver`, a second "approve the plan" pause, a
fallback model for malformed output, and a small web UI for the pause.
