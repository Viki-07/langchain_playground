from langchain_community.chat_models import ChatLlamaCpp
from langchain_core.prompts import ChatPromptTemplate

# 1️⃣ Load the local chat model
chat = ChatLlamaCpp(
    model_path="/Users/vivek/Desktop/model/Phi-3-mini-4k-instruct-q4.gguf",
    n_ctx=4096,
    n_threads=8,
    n_gpu_layers=20,
    max_tokens=256,
    temperature=0.4,
    verbose=False,
)

# 2️⃣ Define a reusable prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful teacher."),
    ("human", "Explain {topic} in simple terms.")
])

# 3️⃣ Create a chain (prompt → model)
chain = prompt | chat

# 4️⃣ Run the chain with input variables
response = chain.invoke({
    "topic": "Mac Os"
})

print("\n=== MODEL OUTPUT ===\n")
print(response.content)
