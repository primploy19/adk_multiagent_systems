import os
import logging
import google.cloud.logging

from dotenv import load_dotenv
from google.adk import Agent
from google.adk.agents import SequentialAgent, ParallelAgent, LoopAgent
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.langchain_tool import LangchainTool
from google.adk.models import Gemini
from google.genai import types

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper


# -----------------------------------
# Logging & Environment
# -----------------------------------

cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()

load_dotenv()
model_name = os.getenv("MODEL")

RETRY_OPTIONS = types.HttpRetryOptions(initial_delay=1, attempts=6)


# -----------------------------------
# Tools
# -----------------------------------

def append_to_state(tool_context: ToolContext, field: str, content: str):
    existing = tool_context.state.get(field, [])
    tool_context.state[field] = existing + [content]
    logging.info(f"[APPENDED to {field}]")
    return {"status": "success"}


def write_file(tool_context: ToolContext, filename: str, content: str):
    directory = "historical_court_outputs"
    os.makedirs(directory, exist_ok=True)

    path = os.path.join(directory, f"{filename}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

    return {"status": "success"}


# -----------------------------------
# Investigation Agents (Parallel)
# -----------------------------------

admirer = Agent(
    name="admirer",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="Researches only positive achievements and legacy.",
    instruction="""
You are The Admirer.
TOPIC: { topic? }

- Use Wikipedia tool.
- Gather ONLY positive achievements.
- Store findings in 'pos_data' using append_to_state.
- Use bullet format.
""",
    tools=[
        LangchainTool(tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())),
        append_to_state,
    ],
)

critic = Agent(
    name="critic",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="Researches controversies and criticisms.",
    instruction="""
You are The Critic.
TOPIC: { topic? }

- Use Wikipedia tool.
- Gather ONLY controversies or criticisms.
- Store findings in 'neg_data' using append_to_state.
- Use bullet format.
""",
    tools=[
        LangchainTool(tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())),
        append_to_state,
    ],
)

investigation_team = ParallelAgent(
    name="investigation_team",
    sub_agents=[admirer, critic],
)


# -----------------------------------
# Judge (Loop)
# -----------------------------------

judge = Agent(
    name="judge",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="Checks balance of positive and negative data.",
    instruction="""
You are The Judge.

POSITIVE DATA:
{ pos_data? }

NEGATIVE DATA:
{ neg_data? }

If either side has less than 1 bullet point:
say "INSUFFICIENT_DATA"

If both sides have at least 1:
say "BALANCED"
""",
)

trial_loop = LoopAgent(
    name="trial_loop",
    sub_agents=[judge],
    max_iterations=5,
    # ✅ ใช้ string expression แทน lambda
    exit_condition="len(state.get('pos_data', [])) >= 1 and len(state.get('neg_data', [])) >= 1"
)


# -----------------------------------
# Verdict Writer
# -----------------------------------

verdict_writer = Agent(
    name="verdict_writer",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="Writes final neutral comparative report.",
    instruction="""
Write the final balanced verdict.

TOPIC:
{ topic? }

POSITIVE DATA:
{ pos_data? }

NEGATIVE DATA:
{ neg_data? }

Write neutral academic comparison.
Use write_file tool:
filename = topic
content = full report
""",
    tools=[write_file],
)


# -----------------------------------
# Full Workflow
# -----------------------------------

historical_court_workflow = SequentialAgent(
    name="historical_court_workflow",
    sub_agents=[
        investigation_team,
        trial_loop,
        verdict_writer,
    ],
)


# -----------------------------------
# Root Agent
# -----------------------------------

root_agent = Agent(
    name="historical_court",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="Conducts a historical court analysis.",
    instruction="""
Ask user which historical figure/event to investigate.
Store it in 'topic' using append_to_state.
Then transfer to historical_court_workflow.
""",
    tools=[append_to_state],
    sub_agents=[historical_court_workflow],
)

