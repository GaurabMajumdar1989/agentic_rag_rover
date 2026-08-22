from dotenv import load_dotenv

load_dotenv()

from agentic_rag_rover.graph.graph import app

def main():
    print("Welcome to Advanced RAG...")
    print(app.invoke(input={"question": "What is agent memory?"}))