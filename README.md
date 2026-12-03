# StudyPlan Agent

A study-schedule assistant that shows how to build a **controlled AI agent**: the LLM decides *which tool to call*, but every calculation and the timetable itself are done by plain, tested Python.

## The problem

Students struggle to turn an exam date, a list of topics and a limited number of study hours into a realistic timetable. A chatbot will happily produce a plan that needs 30 hours of work inside 10 hours. This project does not allow that.

## What it does

- Validates the exam input (dates, hours, topic difficulty, confidence) with Pydantic.
- Calculates the real time budget (study days minus unavailable dates) in Python.
- Ranks topics by difficulty and low confidence. Marks weightage is used only if the student provides it. It is never invented, and any assumption is printed.
- Generates sessions with breaks, a daily limit and revision time.
- Detects impossible plans. It never fakes a fit: it returns a time-shortage warning, the high-priority topics, a reduced-scope plan (full, partial or dropped topics) and the extra hours needed.
- Lets an LLM drive the same tools through real tool calling, with error recovery and an iteration limit.

## Architecture

```
Student
  |
Streamlit UI (app.py)
  |-- Tab "Plan (no LLM)" ---------------------> scheduler.py / tools.py   (pure Python)
  |
  '-- Tab "Ask the agent"
         |
      agent.py  <---- messages / tool results ---->  LLM (tool calling, any OpenAI-compatible API)
         |
         | the LLM picks a tool; Python executes it
         v
      agent_tools.py  (schemas, input validation, safe execution)
         |
         v
      tools.py + scheduler.py
        calculate_available_hours, prioritize_topics, generate_schedule, validate_schedule
```

Key rule: **the LLM never calculates hours or builds the timetable.** It chooses tools and explains the results. The plan shown in the UI always comes from the tool output, not from the LLM's text.

## Project structure

```
studyplan-agent/
|-- app.py                  Streamlit UI
|-- run_demo.py             Run the agent from the command line
|-- requirements.txt
|-- .env.example            Copy to .env (never commit .env)
|-- src/
|   |-- schemas.py          Pydantic models and input validation
|   |-- tools.py            calculate_available_hours, validate_schedule
|   |-- scheduler.py        prioritize_topics, generate_schedule
|   |-- agent_tools.py      Tool registry: JSON schemas + safe execution
|   |-- agent.py            The tool-calling loop
|   |-- llm_client.py       Adapter for OpenAI-compatible chat APIs
|   |-- ui_helpers.py       Form parsing and table helpers (testable)
|   `-- examples.py         Example inputs
`-- tests/                  pytest suite (no API key needed)
```

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS or Linux: `source .venv/bin/activate` and `cp .env.example .env`.

### Configure the LLM (only needed for the agent tab and `run_demo.py`)

Edit `.env`. Any OpenAI-compatible provider works. Example for Google Gemini:

```
LLM_API_KEY=your_key
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=your_model_name
```

Use a model that supports function calling. The "Plan (no LLM)" tab and all tests work without any key.

## Run

```powershell
streamlit run app.py      # web UI
python run_demo.py        # agent from the command line
pytest                    # tests (no API key needed)
```

In the UI, use the sidebar to load the **Impossible example (30h needed, 10h available)**.

## Sample: impossible schedule (30h needed, 10h available)

Input: exam in 2 days, 5 hours per day, topics: APIs and backend basics (10h, difficulty 5, confidence 1), Functions (10h, difficulty 3, confidence 3), Loops (5h, difficulty 1, confidence 5), 20% revision, no marks weightage.

Output (from the Python scheduler, no LLM):

```
status: insufficient_time | required: 30 | available: 10 | extra hours needed: 20
Warnings:
  - Time shortage: 30h needed but only 10h available. About 20h more is needed to cover everything.
  - Only partly covered: Python: APIs and backend basics
  - Not covered (lowest priority): Python: Functions, Python: Loops
Assumptions:
  - No marks weightage was provided, so ranking uses difficulty and confidence only. No weightage was assumed.
  - Revision time = 0.2 x study time for each topic (study once, then revise).

Topic                      Required  Planned  Status
APIs and backend basics    12.0      10.0     Partial
Functions                  12.0      0.0      Dropped
Loops                      6.0       0.0      Dropped

Schedule check passed: 10h scheduled of 10h available.
```

## Sample: agent run with a real LLM

`run_demo.py` with a feasible request (4 Python topics, 3 hours per day, 10 days), using Gemini through the OpenAI-compatible API:

```
Tools called: ['calculate_available_hours', 'generate_schedule']
Stopped: final_answer after 3 LLM call(s)
Plan status: ok | required: 24.0 | available: 30.0
```

The LLM chose both tools itself, and the plan numbers came from the tools.

## Design decisions

- **Deterministic core, LLM at the edges.** Hours, prioritization and scheduling are pure functions with unit tests.
- **Never fake a fit.** If required time exceeds available time, the result is `insufficient_time` with a reduced-scope plan. The reduced plan is itself validated.
- **No invented data.** Missing marks weightage is not guessed. If it is partly missing, the median of the provided values is used and the assumption is shown.
- **Controlled tool failures.** Invalid input, unknown tools, malformed JSON and tool exceptions come back to the LLM as readable errors. The loop continues, and it has a maximum number of iterations.
- **Provider-neutral agent loop.** The loop talks to a small `chat(messages, tools)` interface. Tests use a scripted fake LLM, so they need no network.
- **Portable tool schemas.** Pydantic schemas are simplified (no `$ref`, `exclusiveMinimum`, `format`) because some providers reject them. Validation still happens in Pydantic.
- **Provider quirks handled.** Gemini 3 models require a "thought signature" on tool calls to be sent back. The adapter preserves it.

## Testing

`pytest` covers input validation, time calculation, prioritization, scheduling, impossible plans, the agent loop (tool selection, error recovery, iteration limit, malformed arguments, LLM failures), the provider adapter, the UI helpers and headless runs of the Streamlit app.

## Screenshots

Normal plan:
![Normal plan](docs/screenshots/normal-plan.png)

Impossible schedule (30h needed, 10h available):
![Impossible schedule](docs/screenshots/impossible-plan.png)

Agent tab with tool calls:
![Agent tab](docs/screenshots/agent-tab.png)

## Known limitations

- **The LLM's explanation is not verified.** In one real run, the model wrote that some days "include buffer time / lighter study load", which the tools did not return. The UI shows the plan from the tool output next to the text, and it warns if a time shortage is not mentioned. That check is a keyword and number heuristic, not a proof.
- Scheduling is greedy: topics are placed in priority order, with revision at the end. It is not an optimal timetable.
- Marks weightage and topic hour estimates come from the student. The tool cannot judge whether they are realistic.
- Revision is a fixed fraction of study time per topic. There is no spaced repetition.
- Sessions are placed back to back within a day, with no clock times (no "9:00 to 9:50").
- The agent has been tested live only with Gemini through the OpenAI-compatible API. Other providers should work but are untested.
- Single user and single exam. No saved plans.