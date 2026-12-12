from app.ai.context_builder import ContextBuilder
from app.ai.gemini_service import GeminiService


class RagService:

    def __init__(
        self,
        retriever,
        context_builder,
        gemini_service
    ):
        self.retriever = retriever
        self.context_builder = context_builder
        self.gemini_service = gemini_service

    def answer(self, question):

        # Step 1: Retrieve relevant chunks
        results = self.retriever.retrieve(
            question,
            top_k=5,
            candidate_k=10
        )

        # Step 2: Build context
        context = self.context_builder.build(results)

        # Step 3: Generate answer using Gemini
        answer = self.gemini_service.answer_with_context(
            question,
            context
        )

        return {
            "question": question,
            "context": context,
            "answer": answer,
            "results": results
        }
