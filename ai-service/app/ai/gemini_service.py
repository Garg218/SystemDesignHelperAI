from google import genai

from app.config import GEMINI_API_KEY


class GeminiService:

    def __init__(self):
        self.client = genai.Client(
            api_key=GEMINI_API_KEY
        )

    def ask(self, prompt: str) -> str:

        response = self.client.models.generate_content(
            model="gemini-3.6-flash",
            contents=prompt
        )

        return response.text

    def answer_with_context(self, question, context):

        prompt = f"""
You are a system design assistant.

Answer the user's question using the provided context.

If the answer cannot be found in the context,
say that the information is not available in
the provided documents.

Context:
{context}

Question:
{question}

Answer:
"""

        response = self.client.models.generate_content(
            model="gemini-3.6-flash",
            contents=prompt
        )

        return response.text
