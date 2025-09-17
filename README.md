# Invoice Summarization & Query Assistant

A FastAPI application for ingesting, summarizing, and querying invoice data using LangChain, OpenAI, and Chroma vector database.

## Features
- Ingest invoice text files and store embeddings in a vector database
- Summarize invoices with key details (ID, vendor, amount, tax, due date)
- Query invoices using natural language

## Setup

1. **Clone the repository**
2. **Install dependencies**
   ```powershell
   pip install fastapi langchain langchain-openai chromadb uvicorn
   ```
3. **Set environment variables**
   - Create a `.env` file in the project root:
     ```env
     OPENAI_API_KEY=your_openai_api_key
     LANGCHAIN_API_KEY=your_langchain_api_key
     HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
     GROQ_API_KEY=your_groq_api_key
     ```

## Running the App

```powershell
uvicorn invoice_assistant:app --reload
```

## API Endpoints

### `POST /ingest_invoice`
Upload and ingest an invoice text file.
- **Body:** `file` (UploadFile)
- **Response:** `{ status, chunks }`

### `GET /summarize_invoice?invoice_id=...`
Summarize an invoice by its ID.
- **Query:** `invoice_id` (str)
- **Response:** `{ invoice_id, summary }`

### `GET /query?query=...`
Ask questions about invoices.
- **Query:** `query` (str)
- **Response:** `{ query, answer }`

## Notes
- Only supports plain text invoices for demo. Extend with PDF/Docx parsing for production.
- Ensure API keys are set in environment variables for security.

## License
MIT