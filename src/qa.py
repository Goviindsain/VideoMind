"""Retrieval-augmented question answering over a video transcript."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from .config import Settings


_PROMPT = PromptTemplate.from_template(
    """You are an assistant that answers questions about a YouTube video using only
the transcript excerpts provided below. If the answer is not contained in the
excerpts, say you don't know. Be concise and cite details from the transcript
when helpful.

Transcript excerpts:
{context}

Question: {question}

Answer:"""
)


@dataclass
class Answer:
    text: str
    sources: List[Document]


@dataclass
class QAChain:
    """Minimal LCEL-style retrieval QA built on langchain-core primitives."""

    retriever: object
    llm: ChatOpenAI

    def invoke(self, question: str) -> Answer:
        docs: List[Document] = self.retriever.invoke(question)
        context = "\n\n".join(d.page_content for d in docs)
        prompt_value = _PROMPT.invoke({"context": context, "question": question})
        message = self.llm.invoke(prompt_value)
        text = StrOutputParser().invoke(message)
        return Answer(text=text.strip(), sources=docs)


def build_qa_chain(store: FAISS, settings: Settings, k: int = 4) -> QAChain:
    llm = ChatOpenAI(
        model=settings.chat_model,
        temperature=0.2,
        api_key=settings.openai_api_key,
    )
    retriever = store.as_retriever(search_kwargs={"k": k})
    return QAChain(retriever=retriever, llm=llm)


def ask(chain: QAChain, question: str) -> Answer:
    return chain.invoke(question)
