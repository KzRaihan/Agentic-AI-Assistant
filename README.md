# Agentic AI Assistant

An interactive, tool-using AI assistant built with **LangChain**, **LangGraph**, and **Streamlit**. It can answer general questions, search the web, perform calculations, retrieve information from uploaded PDF documents, check stock prices and current weather, and pause stock-purchase requests for human approval.

## 1. Project Overview

This project demonstrates an agentic workflow in which an LLM can decide whether to respond directly or invoke a tool based on the user's request.

The application uses **LangGraph** to coordinate the conversation and tool-execution cycle. When a tool is called, its result is returned to the LLM so the assistant can produce a contextual response. The Streamlit interface supports streamed answers, multiple conversations, PDF uploads, and approval controls for stock-purchase requests.

### Core capabilities

- **Tool-based reasoning:** The LLM selects an available tool when a request requires an external operation.
- **Web search:** Retrieves current information using Tavily.
- **Calculator:** Evaluates supported mathematical expressions.
- **Stock information:** Retrieves a stock quote through the Alpha Vantage API.
- **Weather information:** Retrieves current weather through OpenWeather.
- **PDF question answering:** Ingests PDF files, creates FAISS embeddings, and retrieves relevant passages for question answering.
- **Human-in-the-Loop (HITL):** Pauses a stock-purchase request until the user approves or rejects it.
- **Conversation management:** Supports multiple chat threads and stores LangGraph checkpoints in SQLite.
- **Streaming interface:** Displays assistant responses as they are generated and shows tool-execution status.

> **Important:** The `purchase_stock` tool in this code is a simulated purchase workflow. It does not connect to a brokerage account or execute a real stock-market transaction. Stock-price information is retrieved separately.

## 2. Architecture

The application follows an LLM-driven tool-calling workflow orchestrated by LangGraph.

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Chat Interface]
    UI -->|Message and thread ID| G[LangGraph StateGraph]
    G --> C[Chat Node - Groq LLM]
    C --> D{Tool required?}
    D -->|No| R[Generate assistant response]
    D -->|Yes| T[ToolNode]
    T --> W[Tavily Web Search]
    T --> CALC[Calculator]
    T --> STOCK[Stock Price]
    T --> WEATHER[Current Weather]
    T --> RAG[PDF RAG - FAISS]
    T --> HITL[Purchase Stock - Human Approval]
    HITL -->|interrupt| AP[Streamlit Approval Controls]
    AP -->|Approve / Reject| RES[Resume LangGraph]
    RES --> C
    W --> C
    CALC --> C
    STOCK --> C
    WEATHER --> C
    RAG --> C
    C --> R
    R --> UI
    G <--> DB[(SQLite Checkpointer)]
    UI -->|PDF upload| ING[PDF Ingestion]
    ING --> EMB[Hugging Face Embeddings]
    EMB --> FAISS[(FAISS Vector Index)]
    FAISS --> RAG
```

### Workflow

1. The user submits a message through the Streamlit chat interface.
2. The message is passed to the LangGraph workflow with a unique conversation thread ID.
3. The Chat Node invokes the Groq-hosted LLM with the conversation context and available tools.
4. The LLM either generates a direct response or requests a tool call.
5. LangGraph's `ToolNode` executes the selected tool.
6. The tool result is added to the conversation, and the workflow returns to the Chat Node.
7. The assistant generates and streams the final response to the user.
8. For a stock-purchase request, LangGraph interrupts execution and waits for the user's approval or rejection before resuming the workflow.

### PDF RAG workflow

1. The user uploads a PDF through the chat input.
2. `PyPDFLoader` extracts the document content.
3. `RecursiveCharacterTextSplitter` divides the content into overlapping chunks.
4. Hugging Face's `sentence-transformers/all-MiniLM-L6-v2` model generates embeddings.
5. FAISS stores the vectors locally.
6. The `rag_tool` retrieves the four most relevant chunks for a question.
7. The retrieved passages are returned to the LLM to generate an answer.

## 3. Tech Stack

| Category | Technology |
|---|---|
| Programming language | Python |
| LLM provider | Groq |
| LLM model | `openai/gpt-oss-120b` |
| Agent framework | LangChain |
| Agent orchestration | LangGraph |
| Frontend | Streamlit |
| Web search | Tavily |
| Stock quote API | Alpha Vantage |
| Weather API | OpenWeather |
| PDF processing | PyPDF |
| Text splitting | RecursiveCharacterTextSplitter |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector database | FAISS |
| Conversation checkpointing | SQLite |
| Environment configuration | python-dotenv |
| Deployment target | Render |

## 4. Example Interaction

The examples below illustrate the intended application workflows.

### Web search

**User:**
> Search for the latest developments in generative AI.

**Assistant workflow:**
- Selects the Tavily search tool.
- Retrieves relevant web results.
- Summarizes the findings in the chat.

### Mathematical calculation

**User:**
> Calculate the square root of 144 multiplied by 5.

**Assistant workflow:**
- Selects the Calculator tool.
- Evaluates the expression.
- Returns the result.

### Stock price

**User:**
> What is the current stock price of AAPL?

**Assistant workflow:**
- Selects the stock-price tool.
- Requests the quote from Alpha Vantage.
- Returns the available API response.

### Weather information

**User:**
> What is the current weather in Dhaka?

**Assistant workflow:**
- Selects the weather tool.
- Resolves the location using OpenWeather geocoding.
- Retrieves and formats current weather information.

### PDF question answering

**User:**
> Upload a PDF and ask: What are the main findings of this document?

**Assistant workflow:**
- Processes and indexes the uploaded PDF.
- Retrieves relevant document passages through FAISS.
- Uses the retrieved context to generate an answer.

### Human-in-the-Loop stock purchase

**User:**
> Purchase 5 shares of AAPL.

**Assistant workflow:**
1. The LLM selects the `purchase_stock` tool.
2. LangGraph's `interrupt()` pauses execution and requests a decision.
3. Streamlit displays **Approve Purchase** and **Reject Purchase** controls.
4. The user makes a decision.
5. `Command(resume=...)` resumes the interrupted workflow with that decision.
6. The tool returns a simulated success or cancellation result.

## 5. Setup and Installation

### Prerequisites

- Python 3.10 or later (use a Python version compatible with the installed dependencies).
- Git.
- API credentials for Groq and Tavily.
- An OpenWeather API key for weather functionality.
- An Alpha Vantage API key for stock-price functionality.

### Step 1: Clone the repository

```bash
git clone https://github.com/KzRaihan/Agentic-AI-Assistant.git
cd Agentic-AI-Assistant
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**macOS / Linux**
```bash
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

The backend imports LangGraph directly. Ensure `langgraph` is explicitly included in `requirements.txt` if it is not installed transitively:

```bash
pip install langgraph
```

### Step 4: Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_api_key
```

**Credential security:** The current `backend.py` contains an Alpha Vantage API key directly in the stock-price request URL. Before publishing or deploying the project, move that key to `ALPHA_VANTAGE_API_KEY` and read it from the environment, then rotate the exposed key. Never commit `.env` or API credentials to GitHub.

### Step 5: Run the application

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (normally `http://localhost:8501`).

## 6. Deployment on Render

The application is designed to run as a Streamlit web service on Render.

### Render configuration

1. Push the project to a GitHub repository.
2. Sign in to [Render](https://render.com/) and create a new **Web Service**.
3. Connect the GitHub repository.
4. Configure the service:

| Setting | Value |
|---|---|
| Runtime | Python |
| Build command | `pip install -r requirements.txt` |
| Start command | `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT` |

5. Add the required API credentials under the Render service's **Environment Variables**.
6. Deploy the service and review the deployment logs for dependency or configuration errors.

### Deployment and persistence considerations

- The application writes conversation checkpoints to `chatbot.db` and the FAISS index to `faiss_db/`.
- These are local filesystem paths. On a hosting platform with an ephemeral filesystem, local data may not survive a restart or redeployment.
- Configure an appropriate persistent disk or move the data to managed storage if conversation checkpoints and document indexes must survive deployments.
- The current SQLite checkpointer and local FAISS index are not, by themselves, a multi-instance persistence solution.
- No live Render URL is included here because one was not present in the supplied source files.

## 7. Project Structure

```text
Agentic-AI-Assistant/
│
├── app.py                 # Streamlit frontend, chat interface,
│                          # conversation management and HITL controls
│
├── backend.py             # Groq LLM, LangGraph workflow,
│                          # tools, PDF RAG and SQLite checkpointer
│
├── requirements.txt       # Python dependencies
│
├── .env                   # Local API credentials (not committed)
├── .gitignore             # Files and credentials excluded from Git
│
├── chatbot.db             # Runtime-generated SQLite checkpoints
│
└── faiss_db/              # Runtime-generated FAISS vector index
```

`chatbot.db` and `faiss_db/` are generated at runtime; they are not part of the three source files supplied for this README.

## 8. Key Learning Outcomes

This project provided practical experience with:

- Building tool-using LLM applications with LangChain.
- Designing stateful agent workflows using LangGraph's `StateGraph`.
- Connecting an LLM to multiple tools through tool binding and `ToolNode`.
- Implementing conditional routing with `tools_condition`.
- Managing conversation state and checkpoints with SQLite.
- Implementing Human-in-the-Loop workflows using `interrupt()` and `Command(resume=...)`.
- Building a document question-answering pipeline using PDF loading, chunking, embeddings, and FAISS retrieval.
- Integrating external APIs for web search, stock quotes, and weather information.
- Developing interactive chat interfaces with Streamlit, including token streaming and tool-status feedback.
- Managing application configuration through environment variables and preparing a Python application for cloud deployment.

## 9. Contribution

Contributions, suggestions, and improvements are welcome.

1. Fork the repository.
2. Create a feature branch:

   ```bash
   git checkout -b feature/your-feature
   ```

3. Commit your changes:

   ```bash
   git commit -m "Add: your feature"
   ```

4. Push the branch:

   ```bash
   git push origin feature/your-feature
   ```

5. Open a Pull Request describing the change.

Please avoid committing API keys, `.env` files, local databases, or generated document indexes.

## 10. Author

**Md Kamruzzaman**  
AI/ML Engineer | Agentic AI Enthusiast

- GitHub: [KzRaihan](https://github.com/KzRaihan)
- LinkedIn: [Md Kamruzzaman](https://www.linkedin.com/in/kzraihan/)

---

If you find this project useful, consider giving the repository a ⭐.
