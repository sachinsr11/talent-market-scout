"""CLI entry point. Runs the agent, handles the clarifying pause, saves outputs."""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from agent import build_graph, log


def build_run_notes(state: dict, asked: list[str], given: str) -> str:
    retries = state.get("search_retries", 0)
    total = len(state.get("postings", []))
    lines = [
        "Questions asked: " + ("; ".join(asked) if asked else "none"),
        "Answers given: " + (given or "n/a"),
        f"Postings analysed: {total}",
        f"Search broaden retries: {retries}",
        "Assumptions: salaries treated as annual; skills come from title + description snippet; "
        "country and currency inferred from location when not specified.",
    ]
    if state.get("error"):
        lines.append("Errors: " + state["error"])
    return "\n".join(lines)


def render_markdown(data: dict) -> str:
    rec = data["recommendations"]
    insights = "\n".join(
        f"- **{i['confidence']}** ({i['postings_count']} postings): {i['finding']}"
        for i in data["insights"]
    )
    skills = ", ".join(rec["top_skills"])
    return "\n".join(
        [
            f"# Market Brief: {rec['job_title']}",
            "",
            "## Summary",
            data["summary"],
            "",
            "## Insights",
            insights,
            "",
            "## Recommendations",
            f"- **Suggested job title:** {rec['job_title']}",
            f"- **Salary band:** {rec['salary_band']}",
            f"- **Top skills to lead with:** {skills}",
            "",
            "## Hiring outlook",
            f"**{data['hiring_outlook']}** — {data['outlook_reason']}",
            "",
            "## Run notes",
            data["run_notes"],
        ]
    )


def save_outputs(run_dir: Path, data: dict, questions: list[str]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "brief.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    (run_dir / "brief.md").write_text(render_markdown(data), encoding="utf-8")
    (run_dir / "questions.txt").write_text(
        "\n".join(questions) if questions else "(no clarifying questions)", encoding="utf-8"
    )


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("--role", required=True, help="e.g. 'Data Analyst'")
    parser.add_argument("--location", required=True, help="e.g. 'Bangalore'")
    parser.add_argument("--seniority", default=None)
    parser.add_argument("--remote", default=None)
    parser.add_argument("--currency", default=None, help="currency preference, e.g. 'USD' (remembered across runs)")
    parser.add_argument("--approve-plan", action="store_true", help="pause to approve/edit the search plan before fetching")
    parser.add_argument("--run-name", default=None, help="folder name under samples/")
    args = parser.parse_args()

    request = f"{args.role} in {args.location}"
    if args.seniority:
        request += f", {args.seniority}"
    if args.remote:
        request += f", {args.remote}"
    if args.currency:
        request += f", salary in {args.currency}"

    graph = build_graph()
    run_name = args.run_name or f"{args.role}_{args.location}".replace(" ", "_").lower()
    config = {"configurable": {"thread_id": run_name}}

    log("run", f"starting '{run_name}'")
    result = graph.invoke({"request": request, "approve_plan": args.approve_plan}, config, version="v2")

    # Human-in-the-loop: keep resuming until there are no more interrupts.
    asked_questions: list[str] = []
    given_answer = ""
    while result.interrupts:
        payload = result.interrupts[0].value
        if isinstance(payload, dict) and "plan" in payload:
            # Second pause: approve or edit the search plan.
            print("\n--- Search plan (approve or edit) ---")
            print(json.dumps(payload["plan"], indent=2))
            print(payload.get("message", "Type 'ok' to approve, or a JSON object of edits."))
            given = input("\nYour response: ").strip()
        else:
            # Clarifying pause: 1-3 questions.
            asked_questions = payload if isinstance(payload, list) else [str(payload)]
            print("\nThe agent needs a bit more information:")
            for i, q in enumerate(asked_questions, 1):
                print(f"  {i}. {q}")
            given = input("\nYour answers: ").strip()
            given_answer = given
        result = graph.invoke(Command(resume=given), config, version="v2")

    state = result.value
    if state.get("error"):
        log("run", f"finished with a warning: {state['error']}")

    brief = state.get("brief")
    if brief is None:
        print("\nNo brief was produced. Check the logs above for errors.")
        return

    data = brief.model_dump(mode="json")
    data["run_notes"] = build_run_notes(state, asked_questions, given_answer)

    run_dir = Path("samples") / run_name
    save_outputs(run_dir, data, asked_questions)
    log("run", f"saved brief.json, brief.md, questions.txt to {run_dir}")


if __name__ == "__main__":
    main()
