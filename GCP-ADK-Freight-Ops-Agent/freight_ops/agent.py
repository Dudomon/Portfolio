"""Agents: a coordinator that prices and quotes, an extraction specialist, and a read-only analyst.

    freight_ops_coordinator
    ├── tool: tender_extractor (AgentTool, Gemini structured output -> LoadTender)
    ├── tool: price_tender      (deterministic validation + policy decision)
    ├── tool: get_lane_rate_stats
    ├── tool: submit_quote      (side effect; human confirmation when the policy says so)
    └── sub-agent: lane_analyst (BigQuery toolset, read-only, for ad-hoc questions)
"""

from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.tools.agent_tool import AgentTool

from freight_ops import config
from freight_ops.schemas import LoadTender
from freight_ops.tools import lane_stats_tool, price_tender_tool, submit_quote_tool

EXTRACTOR_INSTRUCTION = """
You read one freight load-tender email and return the LoadTender record.
Rules:
- City fields contain the city name only; states are two-letter codes.
- Dates are YYYY-MM-DD. A date without a year uses the year of the email's Date header.
- delivery_date is null when the email says ASAP, TBD or flexible.
- equipment is one of: dry van, reefer, flatbed, step deck, power only
  ("van" -> dry van, "drop deck" -> step deck, "refrigerated" -> reefer, "PO" -> power only).
- weight_lbs is an integer number of pounds ("42k" -> 42000).
- offered_rate_usd is the shipper's rate in dollars, or null if they ask for a quote.
- Copy facts only; never guess a value that is not in the email.
"""

COORDINATOR_INSTRUCTION = """
You are the freight operations assistant of a US freight brokerage.

For an inbound load-tender email:
1. Call tender_extractor with the full email text.
2. Call price_tender with the extracted record. If the shipper offered a rate, pass it
   as proposed_rate_usd.
3. If price_tender returns status "invalid", list the problems and ask for the missing
   or wrong facts. Do not quote.
4. Otherwise report the lane history (loads, 25th percentile, median, 75th percentile),
   the suggested rate and the allowed band, and the policy reasons if any.
5. Only call submit_quote when the user asks you to send a quote. Use the suggested rate
   unless the user gives another one. If a human must approve, the system will ask; do
   not try to avoid that step.

Never invent rates, lane statistics or tender facts: every number must come from a tool.
For broader questions about lanes, volumes or trends, transfer to lane_analyst.
Answer concisely.
"""

ANALYST_INSTRUCTION = """
You answer analytical questions about historical freight lanes using BigQuery.
Tables (project {project}, dataset {dataset}):
- lane_history(load_id, origin_state, destination_state, equipment, rate_usd, miles, pickup_date)
- quotes(quote_id, reference, rate_usd, approved_by, payload, created_at)
Write standard SQL with fully qualified table names, select only the columns you need,
and always aggregate; never return more than 50 rows. You have read-only access.
State the date window you used. For pricing a specific tender, transfer back to
freight_ops_coordinator.
"""


def build_extractor(model: str) -> LlmAgent:
    return LlmAgent(
        name="tender_extractor",
        description="Extracts a structured LoadTender from one load-tender email.",
        model=model,
        instruction=EXTRACTOR_INSTRUCTION,
        output_schema=LoadTender,
    )


def build_analyst(model: str) -> LlmAgent:
    from google.adk.integrations.bigquery import BigQueryToolset
    from google.adk.integrations.bigquery.config import BigQueryToolConfig, WriteMode

    toolset = BigQueryToolset(
        tool_filter=["execute_sql", "get_table_info", "list_table_ids"],
        bigquery_tool_config=BigQueryToolConfig(
            write_mode=WriteMode.BLOCKED,
            maximum_bytes_billed=200 * 1024 * 1024,
            max_query_result_rows=50,
            default_project_id=config.project(),
            default_dataset_id=config.dataset(),
            application_name="freight-ops-agent",
        ),
    )
    return LlmAgent(
        name="lane_analyst",
        description="Answers analytical questions about lane history and quotes with read-only BigQuery SQL.",
        model=model,
        instruction=ANALYST_INSTRUCTION.format(project=config.project(), dataset=config.dataset()),
        tools=[toolset],
    )


def build_root_agent(model=None, with_analyst: bool = True) -> LlmAgent:
    model = model or config.model_name()
    return LlmAgent(
        name="freight_ops_coordinator",
        description="Prices and quotes freight load tenders with lane history and approval policy.",
        model=model,
        instruction=COORDINATOR_INSTRUCTION,
        tools=[AgentTool(build_extractor(model)), price_tender_tool, lane_stats_tool, submit_quote_tool],
        sub_agents=[build_analyst(model)] if with_analyst else [],
    )


def build_plugins() -> list:
    """Guardrail and analytics plugins, enabled by configuration."""
    plugins = []
    prompt_template, response_template = config.model_armor_templates()
    if prompt_template or response_template:
        from google.adk.integrations.model_armor import ModelArmorConfig, ModelArmorPlugin

        plugins.append(ModelArmorPlugin(config=ModelArmorConfig(
            prompt_template_name=prompt_template,
            response_template_name=response_template,
            input_blocked_message="This request was blocked by the safety filter.",
            output_blocked_message="The answer was withheld by the safety filter.",
        )))
    if config.analytics_enabled() and config.project():
        from google.adk.plugins.bigquery_agent_analytics_plugin import BigQueryAgentAnalyticsPlugin

        plugins.append(BigQueryAgentAnalyticsPlugin(
            project_id=config.project(), dataset_id=config.dataset(), table_id="agent_events",
            location=config.bq_location()))
    return plugins


def build_app(model=None, with_analyst: bool = True, plugins: list | None = None):
    from google.adk.apps import App

    return App(name="freight_ops", root_agent=build_root_agent(model, with_analyst),
               plugins=build_plugins() if plugins is None else plugins)


app = build_app()
root_agent = app.root_agent
