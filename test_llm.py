# model_path="/Users/vivek/Desktop/model/Phi-3-mini-4k-instruct-q4.gguf"
from langchain_community.chat_models import ChatLlamaCpp
from langchain_core.messages import HumanMessage

chat = ChatLlamaCpp(
    model_path="/Users/vivek/Desktop/model/Phi-3-mini-4k-instruct-q4.gguf",
    n_ctx=4096,
    n_threads=8,
    n_gpu_layers=20,
    max_tokens=256,
    temperature=0.4,
    verbose=False,
)

response = chat.invoke([
    HumanMessage(content="Explain LangChain simply")
])

print("\n=== MODEL OUTPUT ===\n")
print(response.content)
