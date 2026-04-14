from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatLlamaCpp

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# =============================
# CONFIG
# =============================
PDF_PATH = "/Users/vivek/Desktop/Vivek Res.pdf"
MODEL_PATH = "/Users/vivek/Desktop/model/Phi-3-mini-4k-instruct-q4.gguf"

# =============================
# LOAD PDF
# =============================
print("📄 Loading PDF...")
docs = PyPDFLoader(PDF_PATH).load()

# =============================
# SPLIT
# =============================
print("✂️ Splitting...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = splitter.split_documents(docs)
print(f"✅ Chunks: {len(chunks)}")

# =============================
# VECTOR STORE
# =============================
print("🔢 Embeddings...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# =============================
# LLM
# =============================
print("🤖 Loading Phi-3...")
llm = ChatLlamaCpp(
    model_path=MODEL_PATH,
    n_ctx=4096,
    n_gpu_layers=20,
    n_threads=8,
    temperature=0.3,
    max_tokens=512,
)

# =============================
# PROMPT
# =============================
prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant.
Use ONLY the context below to answer the question.
If the answer is not present, say you don't know.

Context:
{context}

Question:
{question}

Answer:
""")

# =============================
# LCEL RAG PIPELINE
# =============================
rag_chain = (
    {
        "context": retriever,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# =============================
# CHAT LOOP
# =============================
print("\n📚 PDF RAG Chat Ready (type 'exit')\n")

while True:
    q = input("🧑 You: ")
    if q.lower() in ["exit", "quit"]:
        break

    answer = rag_chain.invoke(q)
    print("\n🤖 Answer:\n", answer)
    print("\n" + "=" * 50)
