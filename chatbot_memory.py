from langchain_community.chat_models import ChatLlamaCpp
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

# 1️⃣ Load local Phi-3 chat model
chat = ChatLlamaCpp(
    model_path="/Users/vivek/Desktop/model/Phi-3-mini-4k-instruct-q4.gguf",
    n_ctx=4096,
    n_threads=8,
    n_gpu_layers=20,
    max_tokens=256,
    temperature=0.4,
    verbose=False,
)

# 2️⃣ Prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a friendly assistant."),
    ("human", "{input}")
])

chain = prompt | chat

# 3️⃣ Chat history store (in-memory)
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# 4️⃣ Add memory to the chain
chat_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
)

print("🤖 Chatbot started (type 'exit' to quit)\n")

# 5️⃣ Chat loop
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    response = chat_with_memory.invoke(
        {"input": user_input},
        config={"configurable": {"session_id": "vivek"}}
    )

    print("Bot:", response.content)
