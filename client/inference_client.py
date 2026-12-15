import httpx


class InferenceClient:

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        
        self.client = httpx.Client(
            base_url=self.base_url,
            timeout=120
        )

        
    def chat(
        self,
        messages: list[dict],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 200
        ) -> str:

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }

        response = self.client.post(
                "/v1/chat/completions",
                json=payload,
            )

        response.raise_for_status()

        result = response.json()

        return result["choices"][0]["message"]["content"]
        

        def close(self) -> None:
            self.client.close()




