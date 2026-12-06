
import os
import time
import requests
import mock_llm


MODEL_NAME = "openai/gpt-4o-mini"
MAX_RETRIES = 3


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send messages to the LLM and return the generated text.

    Supports the offline mock and a live API.
    Retries rate-limit errors up to three times.
    """

    request_data = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    mode = os.getenv("LLM_MODE", "mock").lower()

    if mode == "live":
        url = mock_llm.URL
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")

        post_request = requests.post

    else:
        url = mock_llm.URL
        api_key = "mock-api-key"
        post_request = mock_llm.post

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    for attempt in range(MAX_RETRIES + 1):

        response = post_request(
            url,
            headers=headers,
            json=request_data,
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if choice["finish_reason"] == "length":
                print("Warning: The response was cut short. Increase max_tokens.")

            return choice["message"]["content"]

        elif response.status_code == 429:

            if attempt < MAX_RETRIES:
                wait_time = 0.05 * (2 ** attempt)
                print(f"Rate limit reached. Retrying in {wait_time:.2f} seconds...")
                time.sleep(wait_time)
            else:
                raise RuntimeError("LLM request failed after 3 retries.")

        else:
            error_message = response.json().get("error", {}).get(
                "message", "Unknown error"
            )
            raise RuntimeError(
                f"LLM request failed: {response.status_code} - {error_message}"
            )
