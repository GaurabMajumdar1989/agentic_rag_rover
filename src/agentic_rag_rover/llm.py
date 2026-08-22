from langchain_openai import ChatOpenAI
import os

llm = ChatOpenAI(
    model=os.environ["LLM_MODEL"],
    base_url=os.environ["OPENROUTER_BASE_URL"],
    api_key=os.getenv("OPENROUTER_API_KEY"),
)