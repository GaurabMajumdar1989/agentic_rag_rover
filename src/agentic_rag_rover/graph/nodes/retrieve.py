from typing import Any, Dict

from agentic_rag_rover.graph.state import GraphState
from agentic_rag_rover.ingestion import retriever

def retrieve(state: GraphState) -> Dict[str, Any]:
    print("..........Retrieving............")
    question=state["question"]
    documents=retriever.invoke(question)

    return {"documents": documents, "question": question}