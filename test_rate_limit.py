
import mock_llm
from llm_client import call_llm


# Reset the mock before this independent test
mock_llm.reset()

messages = [
    {"role": "user", "content": "Hello"}
]

# Make 30 successful requests
for number in range(30):
    call_llm(messages)

print("\nRATE LIMIT TEST")
print("Successful requests:", 30)
print("Total API posts:", mock_llm._state["calls"])
