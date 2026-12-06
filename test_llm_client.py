
import mock_llm
from llm_client import call_llm


# Reset the mock before this independent test
mock_llm.reset()

messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant."
    },
    {
        "role": "user",
        "content": "Hello! Explain what you can do."
    }
]

response = call_llm(messages)

print("LLM RESPONSE:")
print(response)
