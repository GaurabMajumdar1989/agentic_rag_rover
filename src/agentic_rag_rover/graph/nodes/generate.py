from typing import Any, Dict

from agentic_rag_rover.graph.chains.generation import generation_chain

from agentic_rag_rover.graph.state import GraphState

def generate(state: GraphState) -> Dict[str, Any]:
    question = state["question"]
    documents = state["documents"]

    generation = generation_chain.invoke({"context": documents, "question": question})

    print("===== Generation ongoing... =====")

    return {"documents": documents, "question": question, "generation": generation}