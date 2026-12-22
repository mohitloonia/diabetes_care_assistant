"""Hand-written questions to measure the chatbot's search, with no LLM involved.

In-scope questions list which documents contain the answer (checked by hand
in the PDFs). Out-of-scope questions are not about diabetes at all; the
relevance gate should turn them away with "I don't know".
"""

import pandas as pd

from diabetes_care.chatbot.retrieve import Retriever

IN_SCOPE = [
    # question, documents that answer it
    ("What fasting plasma glucose level is used to diagnose diabetes?", {"who_hearts_d", "icmr_stw_t2dm"}),
    ("How should low blood sugar (hypoglycaemia) be treated?", {"who_hearts_d"}),
    ("How often should people with diabetes have their feet examined?", {"who_hearts_d", "icmr_stw_t2dm"}),
    ("How often should a person with diabetes have an eye examination?", {"who_hearts_d"}),
    ("What blood pressure target is recommended for people with diabetes?", {"who_hearts_d", "icmr_stw_t2dm"}),
    ("Who with diabetes should take a statin?", {"who_hearts_d"}),
    ("What is the first medicine usually used for type 2 diabetes?", {"who_hearts_d", "icmr_stw_t2dm"}),
    ("Which adults should be screened for diabetes?", {"icmr_stw_t2dm", "who_hearts_d"}),
    ("How are pregnant women screened for gestational diabetes?", {"icmr_stw_t2dm"}),
    ("What HbA1c target should people with diabetes aim for?", {"icmr_stw_t2dm", "who_hearts_d"}),
    ("What tests should be done when diabetes is first diagnosed?", {"icmr_stw_t2dm", "who_hearts_d"}),
    ("How much salt should an adult eat in a day?", {"nin_dgi_2024"}),
    ("How much added sugar is allowed per day?", {"nin_dgi_2024"}),
    ("What is the glycaemic index of a food?", {"nin_dgi_2024"}),
    ("How much physical activity is recommended each week?", {"nin_dgi_2024", "who_hearts_d"}),
    ("Which cooking oils should we use and how much?", {"nin_dgi_2024"}),
    ("What are ultra-processed foods and why should we limit them?", {"nin_dgi_2024"}),
    ("Should people with diabetes stop smoking?", {"who_hearts_d", "icmr_stw_t2dm"}),
]

OUT_OF_SCOPE = [
    "What is the best laptop for programming?",
    "Who won the cricket world cup in 2011?",
    "How do I cook pasta carbonara?",
    "What is the capital of France?",
    "How do I fix a flat bicycle tyre?",
    "Explain how a car engine works.",
]


def evaluate_retrieval(retriever: Retriever, k: int = 5) -> pd.DataFrame:
    """One row per question: best score, and whether the right document was found."""
    rows = []
    for question, expected in IN_SCOPE:
        results = retriever.search(question, k)
        found = [r["doc_key"] for r in results]
        rows.append({
            "question": question, "in_scope": True,
            "top_score": results[0]["score"],
            "hit_at_1": found[0] in expected,
            "hit_at_k": any(doc in expected for doc in found),
            "top_source": f"{results[0]['doc_key']} p{results[0]['page']}",
        })
    for question in OUT_OF_SCOPE:
        results = retriever.search(question, k)
        rows.append({"question": question, "in_scope": False, "top_score": results[0]["score"],
                     "hit_at_1": None, "hit_at_k": None,
                     "top_source": f"{results[0]['doc_key']} p{results[0]['page']}"})
    return pd.DataFrame(rows)
