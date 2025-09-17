# invoice_assistant.py


import os
import logging
from fastapi import FastAPI, UploadFile, HTTPException, Query
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.vectorstores import Chroma
from langchain.prompts import PromptTemplate

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load API keys from environment variables
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    logger.error("OPENAI_API_KEY not set in environment variables.")
    raise RuntimeError("OPENAI_API_KEY not set.")
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

app = FastAPI(title="Invoice Summarization & Query Assistant")

def get_vectorstore():
    embedding_model = OpenAIEmbeddings()
    persist_dir = "invoice_db"
    return Chroma(persist_directory=persist_dir, embedding_function=embedding_model)

def get_llm():
    return ChatOpenAI(model="gpt-4", temperature=0)

SUMMARY_PROMPT = PromptTemplate(
    input_variables=["context"],
    template="Summarize the following invoice text:\n\n{context}\n\nProvide key details like invoice id, vendor, total amount, tax, and due date."
)

def get_qa_chain(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = get_llm()
    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff"
    )

@app.post("/ingest_invoice")
async def ingest_invoice(file: UploadFile):
    """Ingest invoice text into Chroma DB"""
    try:
        text = await file.read()
        text = text.decode("utf-8")
    except Exception as e:
        logger.error(f"Error reading file: {e}")
        raise HTTPException(status_code=400, detail="Invalid file format or encoding.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = splitter.create_documents([text])
    vectorstore = get_vectorstore()
    try:
        vectorstore.add_documents(docs)
        vectorstore.persist()
    except Exception as e:
        logger.error(f"Error adding documents to vectorstore: {e}")
        raise HTTPException(status_code=500, detail="Failed to ingest invoice.")
    return {"status": "Invoice ingested successfully", "chunks": len(docs)}

@app.get("/summarize_invoice")
async def summarize_invoice(invoice_id: str = Query(..., description="Invoice ID to summarize")):
    """Summarize invoice from DB"""
    vectorstore = get_vectorstore()
    llm = get_llm()
    try:
        results = vectorstore.similarity_search(invoice_id, k=1)
    except Exception as e:
        logger.error(f"Error searching vectorstore: {e}")
        raise HTTPException(status_code=500, detail="Vectorstore search failed.")
    if not results:
        return {"error": "Invoice not found"}
    try:
        summary = llm.predict(SUMMARY_PROMPT.format(context=results[0].page_content))
    except Exception as e:
        logger.error(f"Error generating summary: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate summary.")
    return {"invoice_id": invoice_id, "summary": summary}

@app.get("/query")
async def query_invoice(query: str = Query(..., description="Query about invoices")):
    """Ask questions over invoices"""
    vectorstore = get_vectorstore()
    qa_chain = get_qa_chain(vectorstore)
    try:
        answer = qa_chain.run(query)
    except Exception as e:
        logger.error(f"Error running QA chain: {e}")
        raise HTTPException(status_code=500, detail="Failed to answer query.")
    return {"query": query, "answer": answer}
