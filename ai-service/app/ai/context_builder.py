class ContextBuilder:

    def build(self, results):

        # HybridRetriever returns a list of dictionaries.
        if isinstance(results, list):
            documents = [
                result["text"]
                for result in results
                if result.get("text")
            ]

        # Vector Retriever returns ChromaDB's dictionary format.
        else:
            documents = results.get("documents", [[]])[0]

        return "\n\n".join(documents)
