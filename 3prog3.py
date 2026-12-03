# pip install -U langchain langchain-google-genai langchain-community faiss-cpu pypdf python-dotenv

import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# Load environment variables (expects GOOGLE_API_KEY in .env)
load_dotenv()

PDF_PATH = "1Resume.pdf"  # <-- change to your PDF filename

# 1) Load PDF
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()

# 2) Chunk
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
splits = splitter.split_documents(docs)

# 3) Embed + index (WITH BATCHING TO AVOID RATE LIMITS)
emb = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

# We process in batches of 90 to stay under the 100 RPM free tier limit
batch_size = 90
vectorstore = None

print(f"Total chunks to embed: {len(splits)}")
for i in range(0, len(splits), batch_size):
    batch = splits[i:i + batch_size]
    print(f"Embedding batch {i} to {i + len(batch)}...")
    
    if vectorstore is None:
        # Create the vector store with the first batch
        vectorstore = FAISS.from_documents(batch, emb)
    else:
        # Add subsequent batches to the existing index
        vectorstore.add_documents(batch)
    
    # Wait 60 seconds between batches to reset the rate limit
    if i + batch_size < len(splits):
        print("Waiting 60 seconds to respect API rate limits...")
        time.sleep(60)

retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})

# 4) Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the provided context. If not found, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

# 5) Chain (FIXED: Changed model to Gemini)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

def format_docs(docs): 
    return "\n\n".join(d.page_content for d in docs)

parallel = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
})

chain = parallel | prompt | llm | StrOutputParser()

# 6) Ask questions
print("\nPDF RAG ready. Ask a question (or Ctrl+C to exit).")
q = input("\nQ: ")
ans = chain.invoke(q.strip())
print("\nA:", ans)