import asyncio
from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Load API key from .env
load_dotenv()

# Configure the LLM
model_client = OpenAIChatCompletionClient(
    model="gpt-4o-mini"
)

# Create the HR Assistant Agent
agent = AssistantAgent(
    name="hr_assistant",
    model_client=model_client,
    system_message="You are an HR assistant."
)

# Define the task
async def main():
    try:
        await Console(
            agent.run_stream(
                task=(
                    "Write a job description for a Junior Python "
                    "Developer in exactly five numbered lines. "
                    "Do not include a heading, introduction "
                    "or conclusion."
                )
            )
        )
    finally:
        await model_client.close()

# Execute the agent
if __name__ == "__main__":
    asyncio.run(main())