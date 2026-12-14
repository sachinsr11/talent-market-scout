# Talent Market Scout Agent

A human-in-the-loop AI agent (LangGraph + LangChain) that turns a hiring request into an
evidence-backed market brief: how many jobs are open, what they pay, which skills employers
want, and how hard the role is to fill.

Built as an explicit `StateGraph` with typed state, a clarifying pause (`interrupt()` /
`Command(resume=...)`), tool calling against the real Adzuna jobs API, and Pydantic structured
output.

**Live app:** https://talent-market-scout-joveo123.streamlit.app/

## Setup

1. Install Python 3.10+ and the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and fill in your keys:

   - `GROQ_API_KEY` — from https://console.groq.com
   - `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` — from https://developer.adzuna.com (free)

3. (Optional) set `GROQ_MODEL` (default `openai/gpt-oss-120b`) and `GROQ_FALLBACK_MODEL`
   (e.g. `openai/gpt-oss-20b`) for malformed-output or rate-limit fallback.

## Run

```bash
# A clear request: runs straight through
python run.py --role "Data Analyst" --location "Bangalore"

# An ambiguous request: pauses and asks 1-3 questions, then resumes
python run.py --role "Engineer" --location "Texas"

# Optional: also pause to approve/edit the search plan before fetching
python run.py --role "Data Analyst" --location "Bangalore" --approve-plan

# Optional: set a currency preference (remembered across runs via the Store)
python run.py --role "Data Analyst" --location "Bangalore" --currency USD
```

When the request is ambiguous the agent pauses, prints 1-3 questions, waits for your answers,
then resumes from where it left off.

Output is written to `samples/<run-name>/brief.json` and `brief.md`.

### Note on the Adzuna test tier (limited calls)

Without a credit card, Adzuna gives a limited number of test calls (e.g. 25). The agent caches
every search result in `.cache/adzuna_cache.json`, so re-running the *same* query does not use a
new API call. Delete that file to clear the cache and force fresh results. Each fetch attempt runs
at most 3 searches, so budget your calls across a few runs and reuse the cache while iterating.

## Streamlit UI

```bash
streamlit run app.py
```

A small web UI that runs the agent and handles both pauses (clarify and plan approval) in the
browser. The in-memory checkpointer means a paused run is tied to the running Streamlit process,
so resume it before the app restarts; that's fine for a demo but not durable.

### Deploying to Streamlit Community Cloud

1. Push this repo to GitHub (it already is) and sign in at https://share.streamlit.io with your
   GitHub account.
2. "New app" → select this repository → branch `main` → main file path `app.py`.
3. In the app's **Settings → Secrets**, add your keys as TOML (no `.env` needed):

   ```toml
   GROQ_API_KEY = "gsk_..."
   GROQ_MODEL = "openai/gpt-oss-120b"
   GROQ_FALLBACK_MODEL = "openai/gpt-oss-20b"
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   ```

   If you hit Groq's free-tier TPM limits on the 120b model, use `openai/gpt-oss-20b` for
   `GROQ_MODEL` instead.

4. Deploy. `config.py` copies these secrets into the environment, so the code runs unchanged.

## How it works

```
START -> intake -> recall_preferences -> (clarify?) -> plan_search -> (approve plan?) -> fetch_postings -> (broaden?) -> analyze -> write_brief -> remember_preferences -> END
```

- **intake** extracts role/location/seniority/remote/currency with structured output.
- **recall_preferences** reads a saved currency from the long-term `Store` (applied only if the
  request didn't specify one).
- **clarify** pauses via `interrupt()` if the request is unclear; `run.py` resumes with
  `Command(resume=...)` using the same `thread_id` (the `InMemorySaver` checkpointer keeps state).
- **approve_plan** (optional, `--approve-plan`) adds a second pause so you can approve or edit the
  search plan before fetching.
- Structured output uses Groq's JSON-schema mode, with 2 retries and an optional fallback model
  (`GROQ_FALLBACK_MODEL`) on malformed output.
- **fetch_postings** binds the Adzuna `search_jobs` tool to the model; the model decides which
  searches to run. If too few postings come back, the graph broadens and retries (max 2x).
- **analyze** extracts skills with the LLM (batched), and computes demand and compensation
  (median, middle 50%, pay-disclosure share) in code so every number traces back to real postings.
- **write_brief** produces the final structured brief with Pydantic.
- **remember_preferences** persists an explicitly-requested currency to the `Store` for the next
  run (SQLite-backed, so it survives across CLI runs).

## Files

| File | Purpose |
| --- | --- |
| `llm.py` | Creates the Groq model |
| `config.py` | Loads `.env` (local) or Streamlit secrets (cloud) |
| `models.py` | Pydantic schemas |
| `tools.py` | Adzuna `search_jobs` tool |
| `agent.py` | State, nodes, routing, graph |
| `run.py` | CLI + pause/resume driver + output rendering |
| `app.py` | Streamlit UI |

## Known limitations

- Adzuna returns only a *snippet* of each job description, so skills come from title + snippet.
- Salaries are treated as annual; `salary_is_predicted=1` results are excluded from the
  pay-disclosure share.
- The checkpointer is in-memory, so a paused run must be resumed in the same process.
- Groq structured output is best-effort (not schema-enforced like OpenAI's native mode), but the
  agent retries 2x and falls back to `GROQ_FALLBACK_MODEL` on malformed output.
