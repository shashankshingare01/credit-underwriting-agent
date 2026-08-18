"""
policy_rag.py
-------------
Policy Compliance Agent (retrieval half): chunks the credit policy manual and
retrieves the clauses most relevant to a given query using TF-IDF + cosine
similarity.

This mirrors the RAG pipeline built for Project Samarth. TF-IDF is used here
instead of a neural embedding model (e.g. sentence-transformers) purely so the
project runs fully offline with no model download / API key. Swapping the
vectorizer for `SentenceTransformer("all-MiniLM-L6-v2")` embeddings + FAISS is
a drop-in upgrade - `retrieve()`'s interface would not need to change.
"""

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class PolicyChunk:
    section: str
    text: str


class PolicyRAG:
    def __init__(self, policy_text: str):
        self.chunks = self._chunk(policy_text)
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    @staticmethod
    def _chunk(policy_text: str) -> list:
        """Split the policy doc into clause-level chunks (e.g. '2.1 ...')."""
        pattern = re.compile(r"(\d+\.\d+\s.+?)(?=\n\d+\.\d+\s|\nSection|\Z)", re.DOTALL)
        chunks = []
        current_section = "General"
        for line in policy_text.splitlines():
            if line.strip().startswith("Section"):
                current_section = line.strip()
        for match in pattern.finditer(policy_text):
            clause = match.group(1).strip().replace("\n", " ")
            chunks.append(PolicyChunk(section=current_section, text=clause))
        return chunks

    def retrieve(self, query: str, top_k: int = 3) -> list:
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).flatten()
        top_idx = scores.argsort()[::-1][:top_k]
        return [
            {"clause": self.chunks[i].text, "score": round(float(scores[i]), 3)}
            for i in top_idx if scores[i] > 0
        ]

    @classmethod
    def from_file(cls, path: str) -> "PolicyRAG":
        with open(path, "r", encoding="utf-8") as f:
            return cls(f.read())
