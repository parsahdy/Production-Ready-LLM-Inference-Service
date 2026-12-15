import json
import httpx

from typing import Iterator


class InferenceClient:

    def __init__(self, base_url: str, api_key: str, timeout: float = 120.0) -> None:

        self.client = httpx.Client(
            base_url=base_url,
            timeout=httpx.Timeout(
                timeout=timeout,
                connect=10.0
            ),
            headers = {
                "Authorization": f"Bearer {api_key}"
            }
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
            json=payload
        )

        response.raise_for_status()

        result = response.json()

        return result["choices"][0]["message"]["content"]

    def chat_stream(
        self,
        messages: list[dict],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 200
        ) Iterator[str]:

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True
        }

        with self.client.stream(
            "POST",
            "v1/chat/completions",
            json=payload
        ) as response:

            response.raise_for_status()

            for line in response.iter_lines():
                if not line.startwith("data: "):
                    continue

                data = line[len("data: "):]

                if data == ["DONE"]:
                    break

                chunk = json.loads(data)

                content = chunk["choices"][0]["delta"].get("content")
                if content:
                    yield content



    def close(self) -> None:
        self.client.close()
