
import asyncio
from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Load environment variables
load_dotenv()


# Custom Tool 1: Salary Calculator
def calculate_annual_salary(monthly_salary: float) -> float:
    """Calculate annual salary from monthly salary in INR."""
    return monthly_salary * 12


# Custom Tool 2: Candidate Eligibility
def check_candidate_eligibility(
    experience: float,
    python_skill: bool
) -> str:
    """Check eligibility for a Junior Python Developer role."""

    if 0 <= experience <= 2 and python_skill:
        return "Candidate is eligible for the role."

    return "Candidate does not meet the demo requirements."


# Custom Tool 3: Job Requirements
def get_job_requirements() -> str:
    """Retrieve requirements for a Junior Python Developer."""

    return """
    1. Basic knowledge of Python.
    2. Understanding of SQL.
    3. Knowledge of REST APIs.
    4. Basic knowledge of Git.
    5. Good problem-solving skills.
    """


async def main():

    # Configure the LLM
    model_client = OpenAIChatCompletionClient(
        model="gpt-4o-mini"
    )

    try:
        # Create Agent with custom tools
        agent = AssistantAgent(
            name="hr_assistant",
            model_client=model_client,
            system_message=(
                "You are an HR assistant. "
                "Use the available tools whenever required. "
                "Do not invent tool results."
            ),
            tools=[
                calculate_annual_salary,
                check_candidate_eligibility,
                get_job_requirements
            ],
            reflect_on_tool_use=True
        )

        # Get user input
        user_input = input("Enter your HR question: ")

        # Execute the agent
        await Console(
            agent.run_stream(task=user_input)
        )

    finally:
        await model_client.close()


if __name__ == "__main__":
    asyncio.run(main())
