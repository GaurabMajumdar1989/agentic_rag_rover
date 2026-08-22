from dotenv import load_dotenv

load_dotenv()

from pprint import pprint

from agentic_rag_rover.graph.chains.retrieval_grader import GradeDocuments, retrieval_grader
from agentic_rag_rover.ingestion import retriever
from agentic_rag_rover.graph.chains.generation import generation_chain
from agentic_rag_rover.graph.chains.hallucination_grader import hallucination_grader, GradeHallucinations


def test_retrieval_grader_answer_yes() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    doc_txt = docs[0].page_content

    res: GradeDocuments = retrieval_grader.invoke(
        {"question": question, "document": doc_txt}
    )
    print(f"Retrievedscore {res.binary_score}")
    assert res.binary_score == "yes"

def test_retrieval_grader_answer_no() -> None:
    question = "Was Rover an Overpowered Son of a Gun?....."
    docs = retriever.invoke(question)
    doc_txt = docs[0].page_content

    res: GradeDocuments = retrieval_grader.invoke(
        {"question": question, "document": doc_txt}
    )
    print(f"Retrievedscore {res.binary_score}")
    assert res.binary_score == "no"    

def test_generation_chain() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)

    generation = generation_chain.invoke({"context": docs, "question": question})
    print("==== GENERATING ====")

    pprint(generation)


def test_hallucination_grader_answer_yes() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)

    generation = generation_chain.invoke({"context": docs, "question": question})
    res: GradeHallucinations = hallucination_grader.invoke(
        {"documents": docs, "generation": generation}
    )
    assert res.binary_score


def test_hallucination_grader_answer_no() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)

    res: GradeHallucinations = hallucination_grader.invoke(
        {
            "documents": docs,
            "generation": "In order to make pizza we need to first start with the dough",
        }
    )
    assert not res.binary_score