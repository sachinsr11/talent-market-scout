"""The Talent Market Scout Agent, built as an explicit LangGraph StateGraph.

Each node is a plain function that reads the shared `State` and returns a partial
update (only the keys it changed). Edges decide which node runs next.
"""

import datetime
import json
import sqlite3
import statistics
from collections import Counter
from pathlib import Path
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.config import get_store
from langgraph.graph import END, START, StateGraph
from langgraph.store.sqlite import SqliteStore
from langgraph.types import interrupt

import models

from llm import get_llm, invoke_structured
from models import (
    BatchSkills,
    CompensationAnalysis,
    DemandAnalysis,
    EmployerCount,
    JobPosting,
    MarketAnalysis,
    MarketBrief,
    ParsedRequest,
    SearchPlan,
    SkillCount,
    SkillsAnalysis,
)
from tools import currency_for, search_jobs


def log(step: str, message: str) -> None:
    """Print a clearly labelled log line so failures are easy to trace."""
    print(f"[{step}] {message}")


class State(TypedDict, total=False):
    # intake
    request: str
    role: str
    location: str
    seniority: str | None
    remote: str | None
    currency: str | None
    currency_explicit: bool
    is_clear: bool
    clarification_questions: list[str]
    clarification_answers: str
    clarify_rounds: int
    # options
    approve_plan: bool
    # search
    search_plan: SearchPlan
    postings: list[JobPosting]
    search_retries: int
    search_log: list[str]
    # output
    analysis: MarketAnalysis
    brief: MarketBrief
    error: str


# --- Nodes ---


def intake_node(state: State) -> dict:
    log("intake", "parsing the request")
    request = state["request"]
    answers = state.get("clarification_answers")
    system = (
        "Extract a structured hiring request. If the role is ambiguous (e.g. 'Engineer' "
        "could be software/civil/mechanical) or the location is vague (e.g. 'Texas' could "
        "be a state or a city), set is_clear=false and write 1-3 short clarifying questions."
    )
    if answers:
        questions = state.get("clarification_questions") or []
        asked = "\n".join(f"- {q}" for q in questions) or "- (no questions recorded)"
        log("intake", f"using clarifications: {answers!r}")
        prompt = (
            f"Original request: {request}\n\n"
            f"Questions the user was asked:\n{asked}\n\n"
            f"The user's answers:\n{answers}\n\n"
            "Rewrite the request using these answers. They are more specific than the "
            "original wording, so use them to set the role and location."
        )
        system += (
            " The user has already answered clarifying questions. Merge their answers into "
            "role and location. If the answers are specific enough, set is_clear=true and "
            "return questions=[]. If they are still vague, keep is_clear=false and ask 1-3 "
            "sharper questions that resolve the remaining ambiguity."
        )
    else:
        prompt = request

    parsed = invoke_structured(
        ParsedRequest,
        [
            SystemMessage(system),
            HumanMessage(prompt),
        ]
    )
    log("intake", f"role={parsed.role!r} location={parsed.location!r} clear={parsed.is_clear}")
    return {
        "role": parsed.role,
        "location": parsed.location,
        "seniority": parsed.seniority,
        "remote": parsed.remote,
        "currency": parsed.currency,
        "currency_explicit": parsed.currency is not None,
        "is_clear": parsed.is_clear,
        "clarification_questions": parsed.questions,
    }


def clarify_node(state: State) -> dict:
    """Pause the graph and ask the user 1-3 questions. Contains only the interrupt."""
    questions = state["clarification_questions"]
    round_no = state.get("clarify_rounds", 0) + 1
    log("clarify", f"round {round_no}: pausing to ask {len(questions)} question(s)")
    answers = interrupt(questions)  # graph freezes; resumes with Command(resume=...)
    return {
        "clarification_answers": answers,
        "clarify_rounds": round_no,
    }


def recall_preferences_node(state: State) -> dict:
    """Read a saved currency preference from the long-term Store.

    Only applies it when the user did not already specify a currency in this request.
    """
    if state.get("currency"):
        return {}
    try:
        item = get_store().get(("user", "preferences"), "currency")
    except Exception as e:  # noqa: BLE001 - memory is best-effort
        log("memory", f"could not read store: {e}")
        return {}
    if item and item.value.get("currency"):
        log("memory", f"recalled saved currency {item.value['currency']!r}")
        return {"currency": item.value["currency"]}
    return {}


def plan_search_node(state: State) -> dict:
    log("plan", "building the search plan")
    plan = invoke_structured(
        SearchPlan,
        [
            SystemMessage(
                "Draft a search plan for a job-market analysis. Return the actual values "
                "(title_variants, location, max_days_old, target_postings) as one JSON object - "
                "not a JSON schema or a 'description'/'properties' wrapper."
            ),
            HumanMessage(
                f"Role: {state['role']}\nLocation: {state['location']}\n"
                f"Seniority: {state.get('seniority') or 'any'}\nRemote: {state.get('remote') or 'any'}"
            ),
        ]
    )
    plan.target_postings = min(plan.target_postings, 50)
    log("plan", f"{len(plan.title_variants)} title variants, {plan.max_days_old}-day window")
    return {"search_plan": plan}


def approve_plan_node(state: State) -> dict:
    """Pause so the user can approve or edit the search plan before fetching."""
    plan = state["search_plan"]
    log("approve", "pausing for plan approval")
    response = interrupt(
        {
            "plan": plan.model_dump(),
            "message": "Type 'ok' to approve, or a JSON object of edits (e.g. {\"max_days_old\": 60}).",
        }
    )
    if isinstance(response, str):
        response = response.strip()
        if response and response.lower() not in ("ok", "yes", "y", "approve"):
            try:
                edits = json.loads(response)
                if isinstance(edits, dict):
                    plan = plan.model_copy(update=edits)
                    log("approve", f"plan edited: {edits}")
                else:
                    log("approve", "edits were not a JSON object - keeping the plan")
            except Exception:
                log("approve", f"couldn't parse {response!r} - keeping the plan")
    log("approve", f"proceeding: {plan.title_variants} in {plan.location}, {plan.max_days_old}d")
    return {"search_plan": plan}


def fetch_postings_node(state: State) -> dict:
    log("fetch", "asking the model which searches to run")
    plan = state["search_plan"]

    llm = get_llm().bind_tools([search_jobs])
    response = llm.invoke(
        [
            SystemMessage(
                "You search for job postings using the search_jobs tool. Call it for each title "
                "variant you think will return relevant postings for this market."
            ),
            HumanMessage(
                f"Find job postings for these titles in {plan.location}, from the last "
                f"{plan.max_days_old} days: {', '.join(plan.title_variants)}"
            ),
        ]
    )

    calls = response.tool_calls or []
    if not calls:
        # Safety net: if the model forgot to call the tool, search each variant once.
        log("fetch", "no tool calls from the model - searching each title variant once")
        calls = [
            {
                "name": "search_jobs",
                "args": {"title": t, "location": plan.location, "days": plan.max_days_old},
            }
            for t in plan.title_variants[:3]
        ]

    # Cap searches per round so a single run stays within a small API budget.
    if len(calls) > 3:
        log("fetch", f"model asked for {len(calls)} searches, running the first 3")
    calls = calls[:3]

    raw = []
    for call in calls:
        args = call.get("args", {})
        title = args.get("title", "?")
        results = search_jobs.invoke(args)
        log("fetch", f"search {title!r} -> {len(results)} results")
        raw.extend(results)

    # Dedupe by id, then normalise into JobPosting objects.
    unique = {r["id"]: r for r in raw if r.get("id")}
    postings = [JobPosting(**r) for r in unique.values()]

    attempt = state.get("search_retries", 0) + 1
    entry = f"attempt {attempt}: {len(postings)} postings after dedupe"
    log("fetch", entry)
    return {
        "postings": postings,
        "search_log": list(state.get("search_log", [])) + [entry],
    }


def broaden_node(state: State) -> dict:
    """Widen the search (older postings, add a plain title) before fetching again."""
    retries = state.get("search_retries", 0) + 1
    plan = state["search_plan"]
    plan.max_days_old = min(plan.max_days_old * 2, 120)
    role = state.get("role")
    if role and role.lower() not in [t.lower() for t in plan.title_variants]:
        plan.title_variants.append(role)
    log("broaden", f"retry {retries}: window now {plan.max_days_old} days")
    return {"search_retries": retries, "search_plan": plan}


def analyze_node(state: State) -> dict:
    postings = state["postings"]
    log("analyze", f"analysing {len(postings)} postings")

    # -- Skills (LLM, in batches so we stay inside the context window) --
    skill_counter: Counter = Counter()
    batch_size = 40
    batches = [postings[i : i + batch_size] for i in range(0, len(postings), batch_size)]
    for i, batch in enumerate(batches, 1):
        snippet = "\n".join(f"- {p.id}: {p.title} | {p.description[:300]}" for p in batch)
        result = invoke_structured(
            BatchSkills,
            [
                SystemMessage(
                    "Extract the professional/technical skills mentioned in each posting. Merge "
                    "spelling variants (e.g. 'Postgres'/'PostgreSQL' -> 'PostgreSQL'). List each "
                    "skill at most once per posting."
                ),
                HumanMessage(snippet),
            ]
        )
        for p in result.postings:
            for skill in set(p.skills):
                if skill.strip():
                    skill_counter[skill.strip().lower()] += 1
        log("analyze", f"skills batch {i}/{len(batches)} done")
    top_skills = [SkillCount(skill=s, postings=n) for s, n in skill_counter.most_common(15)]

    # -- Demand (computed in code so the numbers are exact) --
    total = len(postings)
    now = datetime.datetime.now(datetime.timezone.utc)
    recent = 0
    for p in postings:
        if p.created:
            try:
                dt = datetime.datetime.fromisoformat(p.created.replace("Z", "+00:00"))
                recent += 1 if (now - dt).days <= 30 else 0
            except ValueError:
                recent += 1
        else:
            recent += 1
    employers = Counter(p.company for p in postings if p.company)
    top_employers = [EmployerCount(company=c, postings=n) for c, n in employers.most_common(5)]

    # -- Compensation (computed in code) --
    salaries = []
    disclosed = 0
    for p in postings:
        if p.salary_min is not None and not p.salary_is_predicted:
            if p.salary_max is not None:
                salaries.append((p.salary_min + p.salary_max) / 2)
            else:
                salaries.append(p.salary_min)
            disclosed += 1
    median = p25 = p75 = None
    if len(salaries) >= 2:
        p25, median, p75 = statistics.quantiles(salaries, n=4)
    elif len(salaries) == 1:
        p25 = median = p75 = salaries[0]

    currency = state.get("currency") or currency_for(state["location"])
    compensation = CompensationAnalysis(
        median_salary=median,
        p25=p25,
        p75=p75,
        disclosing_share=(disclosed / total) if total else 0.0,
        currency=currency,
    )

    analysis = MarketAnalysis(
        demand=DemandAnalysis(
            total_postings=total,
            recent_postings_30d=recent,
            top_employers=top_employers,
        ),
        compensation=compensation,
        skills=SkillsAnalysis(top_skills=top_skills),
    )
    log("analyze", f"median salary {median} {currency}, {len(top_skills)} skills found")
    return {"analysis": analysis}


def write_brief_node(state: State) -> dict:
    log("brief", "writing the market brief")
    a = state["analysis"]
    comp = a.compensation
    if comp.median_salary is not None:
        pay_line = (
            f"median {comp.median_salary:.0f} {comp.currency}/{comp.period}, "
            f"middle 50% {comp.p25:.0f}-{comp.p75:.0f}, "
            f"{round(comp.disclosing_share * 100)}% disclose pay"
        )
    else:
        pay_line = f"no disclosed salaries ({round(comp.disclosing_share * 100)}% of postings disclose pay)"
    skills_line = ", ".join(f"{s.skill} ({s.postings} postings)" for s in a.skills.top_skills) or "n/a"
    facts = (
        f"Role: {state['role']} in {state['location']}\n\n"
        f"Demand: {a.demand.total_postings} postings ({a.demand.recent_postings_30d} within 30 days). "
        f"Top employers: {', '.join(e.company for e in a.demand.top_employers) or 'n/a'}.\n"
        f"Compensation: {pay_line}.\n"
        f"Top skills: {skills_line}.\n\n"
        "Write a 2-3 sentence summary, 3-6 insights (each with a confidence tag and a "
        "postings_count), a recommendation (job title, salary band, top skills), and a hiring "
        "outlook. Use only the facts above; never invent numbers. For the skills insight, use the "
        "real per-skill posting counts, not the total number of postings."
    )
    brief = invoke_structured(
        MarketBrief,
        [
            SystemMessage("You write concise, evidence-backed talent market briefs."),
            HumanMessage(facts),
        ]
    )
    log("brief", f"outlook={brief.hiring_outlook.value}")
    return {"brief": brief}


def remember_preferences_node(state: State) -> dict:
    """Persist an explicitly-requested currency to the Store for future runs."""
    if not state.get("currency_explicit"):
        return {}
    currency = state.get("currency")
    if not currency:
        return {}
    try:
        get_store().put(("user", "preferences"), "currency", {"currency": currency})
        log("memory", f"saved currency preference {currency!r}")
    except Exception as e:  # noqa: BLE001 - memory is best-effort
        log("memory", f"could not write store: {e}")
    return {}


# --- Routing decisions (the two required conditional edges) ---


def route_after_intake(state: State) -> str:
    if state.get("is_clear", True):
        return "plan_search"
    # Ask at most twice, so an unhelpful answer can't trap the run in a loop.
    if state.get("clarify_rounds", 0) < 2:
        return "clarify"
    log("intake", "still unclear after 2 rounds - proceeding with the broad request")
    return "plan_search"


def route_after_plan(state: State) -> str:
    # Optional second pause: approve/edit the plan before fetching.
    if state.get("approve_plan"):
        return "approve_plan"
    return "fetch_postings"


def route_after_fetch(state: State) -> str:
    plan = state["search_plan"]
    enough = len(state.get("postings", [])) >= plan.target_postings
    retries_left = state.get("search_retries", 0) < 2
    if not enough and retries_left:
        return "broaden"
    return "analyze"


# --- Graph assembly ---


# Pydantic models that live in state must be allowlisted with the checkpointer's
# msgpack serializer, otherwise it warns (and will reject them in a future version).
_CHECKPOINT_ALLOWLIST = [
    models.SearchPlan,
    models.JobPosting,
    models.MarketAnalysis,
    models.MarketBrief,
    models.DemandAnalysis,
    models.CompensationAnalysis,
    models.SkillsAnalysis,
    models.EmployerCount,
    models.SkillCount,
    models.Insight,
    models.Recommendations,
    models.ConfidenceTag,
    models.HiringOutlook,
]


def _checkpointer() -> InMemorySaver:
    return InMemorySaver(
        serde=JsonPlusSerializer(allowed_msgpack_modules=_CHECKPOINT_ALLOWLIST)
    )


def _store() -> SqliteStore:
    """Persistent SQLite store for long-term memory across CLI runs."""
    db = Path(__file__).parent / ".cache" / "store.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db), check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn)
    store.setup()
    return store


def build_graph():
    graph = StateGraph(State)

    graph.add_node("intake", intake_node)
    graph.add_node("recall_preferences", recall_preferences_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("plan_search", plan_search_node)
    graph.add_node("approve_plan", approve_plan_node)
    graph.add_node("fetch_postings", fetch_postings_node)
    graph.add_node("broaden", broaden_node)
    graph.add_node("analyze", analyze_node)
    graph.add_node("write_brief", write_brief_node)
    graph.add_node("remember_preferences", remember_preferences_node)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "recall_preferences")
    graph.add_conditional_edges("recall_preferences", route_after_intake)
    graph.add_edge("clarify", "intake")
    graph.add_conditional_edges("plan_search", route_after_plan)
    graph.add_edge("approve_plan", "fetch_postings")
    graph.add_conditional_edges("fetch_postings", route_after_fetch)
    graph.add_edge("broaden", "fetch_postings")
    graph.add_edge("analyze", "write_brief")
    graph.add_edge("write_brief", "remember_preferences")
    graph.add_edge("remember_preferences", END)

    return graph.compile(checkpointer=_checkpointer(), store=_store())
