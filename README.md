# Agentic AI Assistant
<div align="center">

<img src="assets/agentic-ai-assistant.png" alt="agent-ai-assistant image">

</div>


An interactive, tool-using AI assistant built with **LangChain**, **LangGraph**, and **Streamlit**. It can answer general questions, search the web, perform calculations, answer questions about an uploaded PDF, check stock prices and current weather, and pause simulated stock-purchase requests for human approval.

### Live demo: https://agentic-ai-assistant-k8hb.onrender.com

## 1. Project Overview

This project demonstrates an agentic workflow in which an LLM decides whether to answer directly or call a tool, based on the user's request.

The application uses **LangGraph** to coordinate the conversation and tool-execution cycle. When a tool is called, its result is returned to the LLM so the assistant can write a contextual final answer. The Streamlit interface supports streamed answers, multiple conversations, PDF upload from the chat box, and approve/reject controls for stock-purchase requests.

### Core capabilities

- **Tool-based reasoning:** The LLM selects one of six bound tools when a request needs an external operation.
- **Web search:** Retrieves current information using Tavily (up to 5 results, advanced search depth).
- **Calculator:** Evaluates math expressions, including `math` module functions and `abs`, `round`, `min`, `max`, `sum`.
- **Stock quotes:** Fetches a `GLOBAL_QUOTE` from the Alpha Vantage API.
- **Weather:** Geocodes a location with OpenWeather, then returns current conditions in metric units (condition, temperature, feels-like, humidity, pressure, wind speed, visibility).
- **PDF question answering:** Ingests an uploaded PDF, embeds it into a FAISS index, and retrieves the four most relevant chunks, with source and page metadata, for each question.
- **Human-in-the-Loop (HITL):** Pauses a stock-purchase request until the user clicks **Approve Purchase** or **Reject Purchase**. A pending approval survives a page refresh or a switch between conversations, because it is restored from the saved checkpoint.
- **Conversation management:** Multiple chat threads, with LangGraph checkpoints stored in SQLite and past threads reloadable from the sidebar.
- **Streaming interface:** Shows the assistant's answer as it is generated, plus a status box while a tool runs.

> **Important:** The `purchase_stock` tool is a **simulated** purchase workflow. It does not connect to a brokerage account or execute a real transaction. Stock prices are fetched by a separate tool.

## 2. Architecture

The application follows an LLM-driven tool-calling loop orchestrated by a LangGraph `StateGraph` with two nodes: `chat_node` (the LLM) and `tools` (a `ToolNode`).

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Chat Interface]
    UI -->|Message and thread ID| G[LangGraph StateGraph]
    G --> C[chat_node - Groq LLM]
    C --> D{tools_condition: tool call?}
    D -->|No| R[Final assistant response]
    D -->|Yes| T[tools - ToolNode]
    T --> W[Tavily Web Search]
    T --> CALC[Calculator]
    T --> STOCK[Stock Price]
    T --> WEATHER[Current Weather]
    T --> RAG[PDF RAG - FAISS]
    T --> HITL[Purchase Stock - Human Approval]
    HITL -->|interrupt| AP[Streamlit Approval Controls]
    AP -->|"Command(resume=yes/no)"| RES[Resume LangGraph]
    RES --> C
    W --> C
    CALC --> C
    STOCK --> C
    WEATHER --> C
    RAG --> C
    R --> UI
    G <--> DB[(SQLite Checkpointer)]
    UI -->|PDF upload| ING[PDF Ingestion]
    ING --> EMB[Hugging Face Embeddings]
    EMB --> FAISS[(FAISS Vector Index)]
    FAISS --> RAG
```

### Workflow

1. The user submits a message through the Streamlit chat input.
2. The message is passed to the LangGraph workflow with the current conversation's thread ID.
3. `chat_node` prepends a system prompt (which describes when to use each tool) to the conversation and invokes the Groq-hosted LLM with the tools bound.
4. The LLM either answers directly or requests a tool call.
5. `tools_condition` routes tool calls to the `ToolNode`, which executes the selected tool.
6. The tool result is appended to the conversation and control returns to `chat_node`.
7. The LLM writes the final answer, which Streamlit streams to the user.
8. For a stock purchase, the `purchase_stock` tool calls `interrupt()`. Execution pauses, the pending approval is saved in the checkpoint, and the UI shows approval buttons.

### PDF RAG workflow

1. The user attaches a PDF in the chat input (PDF only).
2. The app writes it to a temporary file and calls `ingest_rag_document`, then deletes the temporary file.
3. `PyPDFLoader` extracts the pages.
4. `RecursiveCharacterTextSplitter` splits them into chunks of 1,000 characters with 200 characters of overlap.
5. `sentence-transformers/all-MiniLM-L6-v2` (via Hugging Face) generates embeddings.
6. FAISS stores the vectors locally in `faiss_db/`.
7. `rag_tool` loads the index and runs a similarity search (`k=4`).
8. The retrieved chunks, with source and page metadata, are returned to the LLM to write the answer.

### Known limitations

- **One shared PDF index.** `faiss_db/` is a single global index. Uploading a new PDF **replaces** the previous one for all conversations, and if several files are attached at once only the first is indexed.
- **Source names are temporary paths.** Because uploads are indexed from a temporary file, the `source` metadata returned by the RAG tool is a temp-file path, not the original filename.
- **Sidebar shows thread IDs.** Conversations are listed by their UUID rather than a readable title, and reloaded conversations show only user and assistant text (tool messages are skipped).
- **Calculator uses `eval`.** Built-ins are removed and only a small allow-list is exposed, but `eval` is not a hardened sandbox. Do not expose the calculator to untrusted users without replacing it with a proper expression parser.
- **FAISS deserialization.** The index is loaded with `allow_dangerous_deserialization=True`. This is safe only because the index is created by the app itself; never load an index file from an untrusted source.

## 3. Tech Stack

| Category | Technology |
|---|---|
| Programming language | Python 3.11 |
| LLM provider | Groq |
| LLM model | `openai/gpt-oss-120b` (temperature 0.1) |
| Agent framework | LangChain |
| Agent orchestration | LangGraph |
| Frontend | Streamlit |
| Web search | Tavily (`langchain-tavily`) |
| Stock quote API | Alpha Vantage |
| Weather API | OpenWeather (geocoding + current weather) |
| PDF processing | PyPDF (`PyPDFLoader`) |
| Text splitting | `RecursiveCharacterTextSplitter` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector database | FAISS (`faiss-cpu`) |
| Conversation checkpointing | SQLite (`langgraph-checkpoint-sqlite`) |
| Environment configuration | python-dotenv |
| Containerization | Docker |
| Deployment target | Render |
| License | Apache 2.0 |

## 4. Example Interaction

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
- Selects the calculator tool.
- Evaluates an expression such as `math.sqrt(144) * 5`.
- Returns the result.

### Stock price

**User:**
> What is the current stock price of AAPL?

**Assistant workflow:**
- Selects the stock-price tool.
- Requests a quote from Alpha Vantage.
- Returns the data from the API response.

### Weather information

**User:**
> What is the current weather in Dhaka?

**Assistant workflow:**
- Selects the weather tool.
- Resolves the location with OpenWeather geocoding.
- Returns a formatted report of current conditions.

### PDF question answering

**User:**
> Upload a PDF and ask: What are the main findings of this document?

**Assistant workflow:**
- Indexes the uploaded PDF into FAISS.
- Retrieves the four most relevant passages.
- Uses them to generate an answer.

### Human-in-the-Loop stock purchase

**User:**
> Purchase 5 shares of AAPL.

**Assistant workflow:**
1. The LLM selects the `purchase_stock` tool.
2. `interrupt()` pauses execution and asks for a decision.
3. Streamlit shows **Approve Purchase** and **Reject Purchase** buttons and disables the chat input.
4. The user clicks a button, which sends `"yes"` or `"no"`.
5. `Command(resume=...)` resumes the paused workflow with that decision.
6. The tool returns a simulated success result if the decision is `"yes"`, and a cancellation result for anything else.

## 5. Setup and Installation

### Prerequisites

- Python 3.11 (the version used by the Docker image). Other versions may work if they are compatible with the pinned dependencies.
- Git.
- API keys for Groq and Tavily.
- An OpenWeather API key for weather.
- An Alpha Vantage API key for stock quotes.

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

`langgraph` is installed as a dependency of `langchain`. If an import error mentions it, install it explicitly with `pip install langgraph`.

The first run downloads the `all-MiniLM-L6-v2` embedding model from Hugging Face, so it needs internet access and may take a moment to start.

### Step 4: Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_api_key
```

| Variable | Used by |
|---|---|
| `GROQ_API_KEY` | `ChatGroq` LLM |
| `TAVILY_API_KEY` | `TavilySearch` web search |
| `OPENWEATHER_API_KEY` | `get_current_weather` |
| `ALPHA_VANTAGE_API_KEY` | `get_stock_price` (see the warning below) |

> **Credential security warning:** In the current `backend.py`, `get_stock_price` has an Alpha Vantage API key written directly in the request URL and does **not** read `ALPHA_VANTAGE_API_KEY` from the environment. Before sharing or deploying the project, load the key with `os.getenv("ALPHA_VANTAGE_API_KEY")`, pass it as a request parameter, and **revoke and replace the exposed key**. Anything committed to Git stays in the repository history. Never commit `.env` or API keys to GitHub.

### Step 5: Run the application

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (normally `http://localhost:8501`).

## 6. Run with Docker

The repository includes a `Dockerfile` based on `python:3.11-slim`. It installs `build-essential` and `libgomp1` (needed by `faiss-cpu`), installs the requirements, and starts Streamlit on port 8501 in headless mode.

```bash
docker build -t agentic-ai-assistant .
docker run -p 8501:8501 --env-file .env agentic-ai-assistant
```

Then open `http://localhost:8501`.

> **Before building an image you plan to share:** the current `.dockerignore` only excludes virtual environments, so `COPY . .` also copies `.env`, `.git`, `chatbot.db`, and `faiss_db/` into the image. Add these to `.dockerignore` so credentials and local conversation or document data never end up in an image:
>
> ```text
> .env
> .git
> __pycache__/
> chatbot.db
> faiss_db/
> ```
>
> Pass secrets at run time with `--env-file` (as above) or your platform's environment settings instead.

## 7. Deployment on Render

The application runs as a Streamlit web service on Render. You can deploy it with either a Python runtime or the included Dockerfile.

### Option A: Python runtime

1. Push the project to a GitHub repository.
2. Sign in to [Render](https://render.com/) and create a new **Web Service**.
3. Connect the GitHub repository.
4. Configure the service:

| Setting | Value |
|---|---|
| Runtime | Python |
| Build command | `pip install -r requirements.txt` |
| Start command | `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT` |

### Option B: Docker

Choose **Docker** as the runtime. Render builds the included `Dockerfile`. The container listens on port 8501; if Render does not detect the port, set the `PORT` environment variable to `8501`.

### Environment variables (both options)

Add `GROQ_API_KEY`, `TAVILY_API_KEY`, `OPENWEATHER_API_KEY`, and `ALPHA_VANTAGE_API_KEY` under the service's **Environment Variables**, then deploy and check the logs for dependency or configuration errors.

### Persistence considerations

- The app writes conversation checkpoints to `chatbot.db` and the FAISS index to `faiss_db/`, both on the local filesystem.
- On a platform with an ephemeral filesystem, including Render without a persistent disk, this data can be lost on restart or redeploy, so past conversations and the indexed PDF may disappear.
- Attach a persistent disk, or move the data to managed storage, if it must survive deployments.
- Local SQLite and a single local FAISS index are not designed for running multiple instances.

## 8. Project Structure

```text
Agentic-AI-Assistant/
│
├── app.py                 # Streamlit frontend: chat interface, PDF upload,
│                          # conversation sidebar and HITL approval controls
│
├── backend.py             # Groq LLM, LangGraph workflow, tools,
│                          # PDF RAG and SQLite checkpointer
│
├── requirements.txt       # Python dependencies
├── Dockerfile             # Container image (Python 3.11, port 8501)
├── .dockerignore          # Files excluded from the Docker build context
├── .gitignore             # Files and credentials excluded from Git
├── LICENSE                # Apache License 2.0
│
├── .env                   # Local API credentials (not committed)
│
├── chatbot.db             # Runtime-generated SQLite checkpoints
└── faiss_db/              # Runtime-generated FAISS vector index
```

`chatbot.db` and `faiss_db/` are created at runtime. They hold your conversation history and the text of uploaded PDFs, so keep them out of version control (add them to `.gitignore` if they are not already excluded).

## 9. Key Learning Outcomes

This project provided practical experience with:

- Building tool-using LLM applications with LangChain.
- Designing stateful agent workflows with LangGraph's `StateGraph`.
- Connecting an LLM to multiple tools through tool binding and `ToolNode`.
- Implementing conditional routing with `tools_condition`.
- Managing conversation state and checkpoints with SQLite.
- Implementing Human-in-the-Loop workflows with `interrupt()` and `Command(resume=...)`, and recovering pending approvals from a checkpoint.
- Building a PDF question-answering pipeline with chunking, embeddings, and FAISS retrieval.
- Integrating external APIs for web search, stock quotes, and weather, including timeout and error handling.
- Building interactive chat interfaces with Streamlit, including token streaming and tool-status feedback.
- Managing configuration with environment variables and packaging the app with Docker for cloud deployment.

## 10. Contribution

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

## 11. License

This project is licensed under the **Apache License 2.0**. See the [LICENSE](LICENSE) file for details.

## 12. Author

**Md Kamruzzaman**  
AI/ML Engineer | Agentic AI Enthusiast

- GitHub: [KzRaihan](https://github.com/KzRaihan)
- LinkedIn: [Md Kamruzzaman](https://www.linkedin.com/in/kzraihan/)

---

