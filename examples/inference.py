"""Send one chat completion request to a vLLM OpenAI-compatible API server.

Run from the repository root, with the workshop virtual environment active:

    export VLLM_API_KEY="<the API key of the vLLM server>"
    python examples/inference.py

The same script works on the GPU server and on a local computer that has an
SSH tunnel to the server (see README, Step 8).
"""

import os
import sys

from openai import OpenAI

# Address of the vLLM API. Keep the trailing /v1.
BASE_URL = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")

# Must match the --served-model-name passed to `vllm serve`.
MODEL = os.environ.get("VLLM_MODEL", "qwen3-8b")

# The API key is read from the environment so it never ends up in source code.
API_KEY = os.environ.get("VLLM_API_KEY")
if not API_KEY:
    sys.exit("VLLM_API_KEY is not set. Run: export VLLM_API_KEY=\"<your key>\"")

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

response = client.chat.completions.create(
    model=MODEL,
    # The conversation so far: an optional system instruction, then the user's question.
    messages=[
        {"role": "system", "content": "You are a helpful research assistant."},
        {"role": "user", "content": "Explain the SIR epidemic model in simple terms."},
    ],
    # Randomness of the output: lower is more deterministic, higher is more varied.
    temperature=0.7,
    # Upper limit on the number of tokens the model may generate for this answer.
    max_tokens=512,
)

print(response.choices[0].message.content)
print()
print(
    f"[model: {response.model} | prompt tokens: {response.usage.prompt_tokens} "
    f"| generated tokens: {response.usage.completion_tokens}]"
)
