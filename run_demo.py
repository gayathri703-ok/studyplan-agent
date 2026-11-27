"""Run the real agent against your LLM provider (needs .env). Usage: python run_demo.py"""
from datetime import date, timedelta

from src.agent import run_agent
from src.llm_client import OpenAICompatibleClient

today = date.today()
exam = today + timedelta(days=10)

REQUEST = f"""My Python exam is on {exam.isoformat()}. I can study 3 hours per day.
Topics (all Python):
- Loops: difficulty 2, confidence 4, about 3 hours
- Functions: difficulty 3, confidence 3, about 4 hours
- File handling: difficulty 4, confidence 2, about 5 hours
- APIs and backend basics: difficulty 5, confidence 1, about 8 hours
I have no marks weightage information. Please make my study plan."""

if __name__ == "__main__":
    result = run_agent(REQUEST, OpenAICompatibleClient.from_env())
    print("Tools called:", [t["tool"] for t in result.trace])
    print("Stopped:", result.stopped_reason, "after", result.iterations, "LLM call(s)")
    if result.plan:
        print("Plan status:", result.plan["status"], "| required:", result.plan["required_hours"],
              "| available:", result.plan["available_hours"])
        for w in result.plan["warnings"]:
            print("WARNING:", w)
    print("\n" + result.final_text)