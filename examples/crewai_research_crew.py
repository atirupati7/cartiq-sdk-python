# mypy: disable-error-code="import-not-found"
"""Run explicitly with CartIQ and model-provider credentials; may incur API charges."""

from crewai import Agent, Crew, Task

from cartiq import CartIQ
from cartiq.integrations.crewai import cartiq_crewai_tools


def main() -> None:
    with CartIQ() as client:
        researcher = Agent(
            role="Shopping researcher",
            goal="Shortlist products using current CartIQ evidence",
            backstory="You compare offers and cite product identifiers and sources.",
            tools=cartiq_crewai_tools(client, only=["search", "product", "offers"]),
        )
        task = Task(
            description=(
                "Shortlist three in-stock USB-C chargers. Compare prices and explain "
                "tradeoffs using CartIQ evidence. Report refusals without inventing facts."
            ),
            expected_output="Three products with SKU IDs, prices, sources and tradeoffs.",
            agent=researcher,
        )
        print(Crew(agents=[researcher], tasks=[task]).kickoff())


if __name__ == "__main__":
    main()
