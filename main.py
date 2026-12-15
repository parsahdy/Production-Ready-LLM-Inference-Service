import os
import time

from client.inference_client import InferenceClient

BASE_URL = os.environ["VLLM_BASE_URL"]
API_KEY = os.environ["VLLM_API_KEY"]

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def main():
    client = InferenceClient(base_url=BASE_URL, api_key=API_KEY)

    try:
        messages = [
            {
                "role": "user",
                "content": "Explain what vLLM is in simple terms."
            }
        ]

        print("Model response:")
        print("-" * 50)

        request_start = time.perf_counter()

        first_chunk_time = None
        previous_chunk_time = None

        chunk_intervals = []
        output_parts = []

        for chunk in client.chat_stream(
            messages=messages,
            model=MODEL_NAME,
            temperature=0.7,
            max_tokens=200
        ):

            current_time = time.perf_counter()

            if first_chunk_time is None:
                first_chunk_time = current_time

            else:
                interval = current_time - previous_chunk_time
                chunk_intervals.append(interval)

            previous_chunk_time = current_time

            output_parts.append(chunk)

            print(chunk, end="", flush=True)

        request_end = time.perf_counter()

        print("\n")
        print("-" * 50)

        if first_chunk_time is None:
            print("No output received.")
            return

        ttft = first_chunk_time - request_start
        total_time = request_end - request_start

        print(f"TTFT: {ttft:.2f} seconds")
        print(f"Total time: {total_time:.2f} seconds")

        if chunk_intervals:
            avg_interval = sum(chunk_intervals) / len(chunk_intervals)

            print(
                f"Average inter-chunk interval: "
                f"{avg_interval:.2f} seconds"
            )

        print(f"Received chunks: {len(output_parts)}")

    finally:
        client.close()


if __name__ == "__main__":
    main()


