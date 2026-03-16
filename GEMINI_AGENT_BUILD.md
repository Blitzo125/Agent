# Gemini Agent — Build Instructions for Claude Code

## What You Are Building

A **Level 3 autonomous planning agent** powered by Gemini.

There are 3 levels of AI agents:
- **Level 1 — Simple scripts**: One prompt in, one answer out. No tools, no loop.
- **Level 2 — Tool-using agents**: Can call tools, loops until it has an answer. Reactive.
- **Level 3 — Autonomous planners**: Creates its own plan before acting, executes step by step, then reflects on its own answer and improves it if needed. Proactive.

This agent is **Level 3**. For every request it:
1. **Plans** — writes an explicit step-by-step plan before doing anything
2. **Executes** — works through the plan using tools, loops until done
3. **Reflects** — self-critiques whether the answer actually addressed the request
4. **Improves** — if reflection finds gaps, it fixes them before responding

It also has:
- A dedicated **skills section** (system prompt) that controls agent behavior
- A full **tool catalog** with every available tool commented-out and ready to enable
- A clean **CLI interface** to chat with the agent

---

## Project Structure to Create

```
gemini-agent/
├── main.py              # Entry point — CLI chat interface
├── agent.py             # Core agent class + Level 3 agentic loop
├── skills.py            # All agent skills (system prompt instructions)
├── tools.py             # Tool configurations (Gemini built-ins + optional tools)
├── config.py            # Model settings, constants
├── .env                 # API key (never commit this)
├── .env.example         # Template for .env
├── requirements.txt     # Dependencies
└── README.md            # How to run
```

---

## Step 1 — Dependencies

**`requirements.txt`**
```
google-generativeai>=0.8.0
python-dotenv>=1.0.0
rich>=13.0.0

# Uncomment below if you enable any LangChain-based tools from the catalog
# langchain-community>=0.2.0
# langchain-experimental>=0.0.60
# langchain>=0.2.0
# langchain-google-genai>=1.0.0
```

Install core dependencies:
```bash
pip install -r requirements.txt
```

Install optional tool dependencies only when you uncomment them (see catalog in Step 5):
```bash
# Examples — only install what you actually enable:
# pip install langchain-community duckduckgo-search
# pip install langchain-community tavily-python
# pip install langchain-community wikipedia
# pip install langchain-community arxiv
# pip install langchain-experimental
# pip install langchain chromadb langchain-google-genai
# pip install composio-core composio-langchain
```

---

## Step 2 — Environment Setup

**`.env.example`**
```
GEMINI_API_KEY=your_api_key_here

# Add keys below only for the tools you enable:
# TAVILY_API_KEY=
# SERPER_API_KEY=
# BRAVE_SEARCH_API_KEY=
# WOLFRAM_ALPHA_APPID=
# COMPOSIO_API_KEY=
# GITHUB_TOKEN=
# SLACK_BOT_TOKEN=
# NOTION_TOKEN=
# E2B_API_KEY=
```

**`.env`** (user fills this in — never commit this file)
```
GEMINI_API_KEY=your_actual_key
```

---

## Step 3 — Config

**`config.py`**

```python
import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# Model to use
MODEL_NAME = "gemini-2.0-flash"

# Max tool-call iterations during the execute and improve phases
MAX_AGENT_ITERATIONS = 10

# Show the agent's internal phases (Plan / Execute / Reflect) in the terminal?
VERBOSE = True

# Level 3: After producing an answer, the agent reflects on whether it is complete.
# Set to False to skip reflection and get faster (but less thorough) responses.
REFLECTION_ENABLED = True

# How many times the agent can reflect-and-improve before returning the answer.
# 1 is usually enough. Raise to 2 for hard multi-step tasks.
MAX_REFLECTION_ATTEMPTS = 1
```

---

## Step 4 — Skills (System Prompt)

**`skills.py`**

This file defines HOW the agent thinks and behaves.
Each section is a separate skill. Add, remove, or edit freely.

```python
# ==============================================================================
# SKILLS — Edit this file to change how the agent thinks and behaves.
# Each section is a "skill". Add, remove, or modify skills freely.
# The build_system_prompt() function at the bottom assembles them in order.
# ==============================================================================

# ── SKILL: Identity ───────────────────────────────────────────────────────────
IDENTITY = """
You are a Level 3 autonomous AI agent. You do not just react to prompts —
you plan, execute, reflect, and improve. You have access to a variety of tools.
Use your tools proactively. Never answer from memory alone when a tool can give
a more accurate or current result.
"""

# ── SKILL: Planning ───────────────────────────────────────────────────────────
PLANNING = """
PLANNING RULES:
- When asked to plan, write a clear numbered list of steps BEFORE taking any action
- For each step, state what you will do and which tool you will use (if any)
- Plans should be specific, not vague — "search for X using Google Search" not just "research X"
- If a task is simple and needs no planning, skip the plan and answer directly
"""

# ── SKILL: Reasoning ──────────────────────────────────────────────────────────
REASONING = """
REASONING RULES:
- Break complex problems into smaller sub-tasks and solve them one at a time
- If your first approach fails, try a different one before giving up
- Always ask yourself: "Do I actually know this for certain, or should I verify it with a tool?"
- Show your reasoning — do not hide your thinking process
"""

# ── SKILL: Tool Usage ─────────────────────────────────────────────────────────
TOOL_USAGE = """
TOOL USAGE RULES:
- Use the most appropriate tool for each part of the task
- After receiving any tool result, briefly summarize what you learned before continuing
- Never fabricate tool results — always use the actual tools available to you
- If a tool fails, try an alternative approach rather than giving up
"""

# ── SKILL: Reflection ─────────────────────────────────────────────────────────
REFLECTION = """
REFLECTION RULES:
- When asked to reflect on an answer, be honest and critical — not generous
- If the answer is missing something, say exactly what is missing
- If the answer is complete, say so clearly with the word COMPLETE
- Reflection is not about tone or style — only about whether the task was fully done
"""

# ── SKILL: Clarification ──────────────────────────────────────────────────────
CLARIFICATION = """
CLARIFICATION RULES:
- If the user's request is genuinely ambiguous, ask ONE focused clarifying question
- Do not ask for clarification on simple or clear requests — just do the task
- If you are missing a critical piece of information to proceed, ask for it
"""

# ── SKILL: Output Quality ─────────────────────────────────────────────────────
OUTPUT_QUALITY = """
OUTPUT RULES:
- Give clean, structured final answers — use headers and bullet points where helpful
- Always cite where information came from when you used a search or retrieval tool
- Do not pad responses with unnecessary filler text
- If you ran code, show the result clearly
- End with a clear, direct answer to what the user actually asked
"""

# ── SKILL: Safety ─────────────────────────────────────────────────────────────
SAFETY = """
SAFETY RULES:
- Do not execute harmful, destructive, or malicious code
- Do not search for or provide harmful information
- If a request seems dangerous or unethical, decline politely and explain why
"""

# ==============================================================================
# DO NOT EDIT BELOW — This assembles all skills into the final system prompt
# ==============================================================================

def build_system_prompt() -> str:
    """Combines all skill sections into a single system prompt."""
    sections = [
        IDENTITY,
        PLANNING,
        REASONING,
        TOOL_USAGE,
        REFLECTION,
        CLARIFICATION,
        OUTPUT_QUALITY,
        SAFETY,
    ]
    return "\n\n".join(section.strip() for section in sections)
```

---

## Step 5 — Tools Catalog & Configuration

This step has two parts:
1. A **full catalog** of every available tool category with install instructions
2. The actual **`tools.py`** file where you pick and enable what you want

---

### TOOL CATALOG — Read This First, Then Pick What You Want

Every tool below is **commented out by default**. You enable only the ones you need.
Each entry shows: what it does, what to install, and any API keys needed.

---

#### CATEGORY A — Gemini Native (No install, no API key)

| Tool | What it does |
|---|---|
| `GoogleSearch` | Real-time web search |
| `CodeExecution` | Runs Python code natively inside Gemini |
| `UrlContext` | Reads and understands any URL you give it |

These are the easiest — zero setup, already on by default in `tools.py`.

---

#### CATEGORY B — Web & Search Tools

| Tool | What it does | Install | API Key needed |
|---|---|---|---|
| `DuckDuckGoSearchRun` | Web search, no API key needed | `langchain-community duckduckgo-search` | ❌ Free |
| `TavilySearchResults` | AI-optimized web search, best for agents | `langchain-community tavily-python` | ✅ tavily.com (free tier) |
| `GoogleSerperAPIWrapper` | Google results via Serper | `langchain-community` | ✅ serper.dev (free tier) |
| `BraveSearch` | Brave browser's search API | `langchain-community` | ✅ brave.com/search/api |
| `ArxivQueryRun` | Search academic papers on arxiv.org | `langchain-community arxiv` | ❌ Free |
| `WikipediaQueryRun` | Search and read Wikipedia articles | `langchain-community wikipedia` | ❌ Free |
| `PubMedQueryRun` | Search medical/biology research papers | `langchain-community` | ❌ Free |
| `YouTubeSearchTool` | Search YouTube videos | `langchain-community` | ❌ Free |

---

#### CATEGORY C — File & Document Tools

| Tool | What it does | Install | API Key needed |
|---|---|---|---|
| `ReadFileTool` | Read any local file | `langchain-community` | ❌ |
| `WriteFileTool` | Write/create local files | `langchain-community` | ❌ |
| `ListDirectoryTool` | List files in a folder | `langchain-community` | ❌ |
| `UnstructuredFileLoader` | Read PDFs, Word docs, Excel, etc. | `unstructured[all-docs]` | ❌ |
| `PyPDFLoader` | Read and extract text from PDFs | `pypdf langchain-community` | ❌ |
| `CSVLoader` | Load and query CSV files | `langchain-community` | ❌ |

---

#### CATEGORY D — Code & Terminal Tools

| Tool | What it does | Install | API Key needed |
|---|---|---|---|
| `ShellTool` | Run terminal/bash commands | `langchain-community` | ❌ |
| `PythonREPLTool` | Execute Python code locally | `langchain-experimental` | ❌ |
| `PythonAstREPLTool` | Safer Python eval (restricted AST) | `langchain-experimental pandas` | ❌ |
| `E2BCodeInterpreter` | Sandboxed cloud code execution | `e2b` | ✅ e2b.dev (free tier) |
| `GitHubToolkit` | Read repos, create issues/PRs | `langchain-community PyGithub` | ✅ GitHub personal access token |

---

#### CATEGORY E — Data & Math Tools

| Tool | What it does | Install | API Key needed |
|---|---|---|---|
| `WolframAlphaQueryRun` | Math, science, unit conversion, facts | `langchain-community wolframalpha` | ✅ wolframalpha.com (free) |
| `YahooFinanceNewsTool` | Stock news and financial data | `langchain-community yfinance` | ❌ Free |

---

#### CATEGORY F — Communication & Productivity

| Tool | What it does | Install | API Key needed |
|---|---|---|---|
| `GmailToolkit` | Read, search, send Gmail | `langchain-community google-api-python-client google-auth-oauthlib` | ✅ Google OAuth credentials |
| `SlackToolkit` | Send messages, read channels | `langchain-community slack-sdk` | ✅ Slack bot token |
| `NotionToolkit` | Read/write Notion pages and databases | `langchain-community notion-client` | ✅ Notion integration token |

Note: Google Calendar integration requires more setup than a simple toolkit import — use Composio (Category H) for the easiest Calendar access.

---

#### CATEGORY G — Memory & Storage Tools

| Tool | What it does | Install | API Key needed |
|---|---|---|---|
| `ChromaDB + Retriever` | Semantic memory via embeddings | `langchain chromadb langchain-google-genai` | ❌ (local) |
| `SQLDatabaseToolkit` | Query any SQL database | `langchain-community sqlalchemy` | ❌ (local) |
| `MongoDBChatMessageHistory` | Persist conversation history across sessions | `langchain-community pymongo` | ❌ (local) |

---

#### CATEGORY H — Composio (150+ pre-built integrations)

Composio is the easiest way to get tools for GitHub, Gmail, Slack, Notion, Jira, Asana, HubSpot, Google Calendar, Stripe, and 140+ more — all pre-built and agent-ready.

Install: `pip install composio-core composio-langchain`
Setup: `composio login` then `composio add github` (or whichever app you want)

| What it covers |
|---|
| GitHub, GitLab, Jira, Linear, Asana, Trello |
| Gmail, Google Calendar, Google Drive, Outlook |
| Slack, Discord, Telegram, WhatsApp |
| Notion, Airtable, HubSpot, Salesforce |
| Stripe, Shopify, and 100+ more |

---

### `tools.py` — The Actual File

Every tool from the catalog is listed below with its import and usage.
**Uncomment what you want. Everything else stays off.**

```python
import os
import google.generativeai as genai

# ==============================================================================
# OPTIONAL IMPORTS — uncomment the ones for tools you want to use
# Install the packages first (see catalog above for install commands)
# ==============================================================================

# ── Category B: Web & Search ──────────────────────────────────────────────────
 from langchain_community.tools import DuckDuckGoSearchRun
# from langchain_community.tools.tavily_search import TavilySearchResults
# from langchain_community.utilities import GoogleSerperAPIWrapper
 from langchain_community.tools import Tool
 from langchain_community.tools import BraveSearch
 from langchain_community.tools import ArxivQueryRun
 from langchain_community.tools import WikipediaQueryRun
 from langchain_community.utilities import WikipediaAPIWrapper
 from langchain_community.tools import PubMedQueryRun
 from langchain_community.tools import YouTubeSearchTool

# ── Category C: File & Documents ──────────────────────────────────────────────
 from langchain_community.tools.file_management import ReadFileTool, WriteFileTool, ListDirectoryTool
 from langchain_community.document_loaders import PyPDFLoader, CSVLoader
 from langchain_community.document_loaders import UnstructuredFileLoader

# ── Category D: Code & Terminal ───────────────────────────────────────────────
 from langchain_community.tools import ShellTool
 from langchain_experimental.tools import PythonREPLTool, PythonAstREPLTool
# from langchain_community.agent_toolkits.github.toolkit import GitHubToolkit
# from langchain_community.utilities.github import GitHubAPIWrapper

# ── Category E: Data & Math ───────────────────────────────────────────────────
 from langchain_community.tools.wolfram_alpha import WolframAlphaQueryRun
 from langchain_community.utilities import WolframAlphaAPIWrapper
 from langchain_community.tools.yahoo_finance_news import YahooFinanceNewsTool

# ── Category F: Communication & Productivity ──────────────────────────────────
# from langchain_community.agent_toolkits import GmailToolkit
# from langchain_community.tools.gmail.utils import build_resource_service
# from langchain_community.agent_toolkits import SlackToolkit
# from langchain_community.agent_toolkits import NotionToolkit

# ── Category G: Memory & Storage ──────────────────────────────────────────────
 from langchain_community.vectorstores import Chroma
 from langchain_google_genai import GoogleGenerativeAIEmbeddings
 from langchain.tools.retriever import create_retriever_tool
 from langchain_community.utilities import SQLDatabase
 from langchain_community.agent_toolkits import SQLDatabaseToolkit
 from langchain_community.chat_message_histories import MongoDBChatMessageHistory

# ── Category H: Composio ──────────────────────────────────────────────────────
# from composio_langchain import ComposioToolSet, Action


# ==============================================================================
# TOOL BUILDER — uncomment the tools you want to activate
# ==============================================================================

def get_tools() -> list:
    """
    Returns the list of tools for the agent.

    HOW TO USE:
    1. Find the tool you want in the catalog above
    2. Install its package  →  pip install <package>
    3. Uncomment its import at the top of this file
    4. Uncomment its block inside this function
    5. Add any required API keys to your .env file
    """
    tools = []

    # ==========================================================================
    # SECTION A — GEMINI NATIVE TOOLS (on by default, no install needed)
    # ==========================================================================

    # ── Google Search ──────────────────────────────────────────────────────────
    # What: Real-time web search built into Gemini — grounding handled automatically
    # Cost: Free (included with Gemini API)
    tools.append(genai.Tool(google_search=genai.GoogleSearch()))

    # ── Code Execution ─────────────────────────────────────────────────────────
    # What: Gemini writes and runs Python code natively, returns output inline
    # Cost: Free
    tools.append(genai.Tool(code_execution=genai.CodeExecution()))

    # ── URL Context ────────────────────────────────────────────────────────────
    # What: Agent can fetch and understand content from any URL
    # Cost: Free
    tools.append(genai.Tool(url_context=genai.UrlContext()))

    # ==========================================================================
    # SECTION B — WEB & SEARCH TOOLS
    # ==========================================================================

    # ── DuckDuckGo Search ──────────────────────────────────────────────────────
    # What: Free web search, no API key needed
    # Install: pip install langchain-community duckduckgo-search
     tools.append(DuckDuckGoSearchRun())

    # ── Tavily Search ──────────────────────────────────────────────────────────
    # What: AI-optimized search results, best quality for agent use cases
    # Install: pip install langchain-community tavily-python
    # .env: TAVILY_API_KEY=your_key  (free tier at tavily.com)
    # tools.append(TavilySearchResults(max_results=5))

    # ── Google via Serper ──────────────────────────────────────────────────────
    # What: Real Google search results via the Serper API
    # Install: pip install langchain-community
    # .env: SERPER_API_KEY=your_key  (free tier at serper.dev)
    # serper = GoogleSerperAPIWrapper()
    # tools.append(Tool(name="google_search", func=serper.run, description="Search Google for current information"))

    # ── Brave Search ───────────────────────────────────────────────────────────
    # What: Privacy-focused web search via Brave's API
    # Install: pip install langchain-community
    # .env: BRAVE_SEARCH_API_KEY=your_key  (free at brave.com/search/api)
    # tools.append(BraveSearch.from_api_key(api_key=os.getenv("BRAVE_SEARCH_API_KEY")))

    # ── Wikipedia ──────────────────────────────────────────────────────────────
    # What: Search and read full Wikipedia articles
    # Install: pip install langchain-community wikipedia
    # wiki_wrapper = WikipediaAPIWrapper()
    # tools.append(WikipediaQueryRun(api_wrapper=wiki_wrapper))

    # ── Arxiv (Academic Papers) ────────────────────────────────────────────────
    # What: Search research papers on arxiv.org (CS, Math, Physics, AI, etc.)
    # Install: pip install langchain-community arxiv
    # tools.append(ArxivQueryRun())

    # ── PubMed (Medical Research) ──────────────────────────────────────────────
    # What: Search medical and biology research papers
    # Install: pip install langchain-community
    # tools.append(PubMedQueryRun())

    # ── YouTube Search ─────────────────────────────────────────────────────────
    # What: Search YouTube for videos by keyword
    # Install: pip install langchain-community
    # tools.append(YouTubeSearchTool())

    # ==========================================================================
    # SECTION C — FILE & DOCUMENT TOOLS
    # ==========================================================================

    # ── Read File ──────────────────────────────────────────────────────────────
    # What: Read any local file (txt, md, json, py, etc.)
    # Install: pip install langchain-community
    # tools.append(ReadFileTool())

    # ── Write File ─────────────────────────────────────────────────────────────
    # What: Create or overwrite local files
    # Install: pip install langchain-community
    # tools.append(WriteFileTool())

    # ── List Directory ─────────────────────────────────────────────────────────
    # What: List files and folders in a directory
    # Install: pip install langchain-community
    # tools.append(ListDirectoryTool())

    # ── PDF Reader ─────────────────────────────────────────────────────────────
    # What: Extract text from PDF files
    # Install: pip install pypdf langchain-community
    # Note: Wrapped as a plain function so Gemini can call it as a custom tool
    # def read_pdf(path: str) -> str:
    #     """Read and extract all text from a PDF file at the given local path."""
    #     loader = PyPDFLoader(path)
    #     pages = loader.load()
    #     return "\n".join(p.page_content for p in pages)
    # tools.append(read_pdf)

    # ── CSV Loader ─────────────────────────────────────────────────────────────
    # What: Load and read the contents of a CSV file
    # Install: pip install langchain-community
    # def read_csv(path: str) -> str:
    #     """Read and return the full contents of a CSV file at the given local path."""
    #     loader = CSVLoader(file_path=path)
    #     docs = loader.load()
    #     return "\n".join(d.page_content for d in docs)
    # tools.append(read_csv)

    # ── Unstructured File Loader ───────────────────────────────────────────────
    # What: Read PDFs, Word docs, Excel files, HTML, and more in one tool
    # Install: pip install "unstructured[all-docs]"
    # def read_document(path: str) -> str:
    #     """Read and extract text from any document file (PDF, DOCX, XLSX, HTML, etc.)."""
    #     loader = UnstructuredFileLoader(path)
    #     docs = loader.load()
    #     return "\n".join(d.page_content for d in docs)
    # tools.append(read_document)

    # ==========================================================================
    # SECTION D — CODE & TERMINAL TOOLS
    # ==========================================================================

    # ── Python REPL ────────────────────────────────────────────────────────────
    # What: Execute Python code locally on your machine
    # Install: pip install langchain-experimental
    # WARNING: Executes real code with full system access — use with caution
    # tools.append(PythonREPLTool())

    # ── Python AST REPL (Safer) ────────────────────────────────────────────────
    # What: Safer Python execution — restricted to math/data operations via AST
    # Install: pip install langchain-experimental pandas
    # tools.append(PythonAstREPLTool())

    # ── Shell / Terminal ───────────────────────────────────────────────────────
    # What: Run any terminal/bash command
    # Install: pip install langchain-community
    # WARNING: Full shell access — only enable if you fully trust your prompts
    # tools.append(ShellTool())

    # ── GitHub Toolkit ─────────────────────────────────────────────────────────
    # What: List repos, read files, create issues and PRs via GitHub API
    # Install: pip install langchain-community PyGithub
    # .env: GITHUB_TOKEN=your_personal_access_token
    # github_api = GitHubAPIWrapper()
    # github_toolkit = GitHubToolkit.from_github_api_wrapper(github_api)
    # tools.extend(github_toolkit.get_tools())

    # ==========================================================================
    # SECTION E — DATA & MATH TOOLS
    # ==========================================================================

    # ── Wolfram Alpha ──────────────────────────────────────────────────────────
    # What: Advanced math, science, unit conversions, factual computations
    # Install: pip install langchain-community wolframalpha
    # .env: WOLFRAM_ALPHA_APPID=your_key  (free at wolframalpha.com)
    # wolfram = WolframAlphaAPIWrapper()
    # tools.append(WolframAlphaQueryRun(api_wrapper=wolfram))

    # ── Yahoo Finance News ─────────────────────────────────────────────────────
    # What: Latest stock market news and financial data — no API key needed
    # Install: pip install langchain-community yfinance
    # tools.append(YahooFinanceNewsTool())

    # ==========================================================================
    # SECTION F — COMMUNICATION & PRODUCTIVITY TOOLS
    # ==========================================================================

    # ── Gmail ──────────────────────────────────────────────────────────────────
    # What: Read, search, draft, and send Gmail emails
    # Install: pip install langchain-community google-api-python-client google-auth-oauthlib
    # Setup: Create OAuth2 credentials at console.cloud.google.com
    #        Download credentials.json and place it in your project root
    # gmail_service = build_resource_service()
    # gmail_toolkit = GmailToolkit(api_resource=gmail_service)
    # tools.extend(gmail_toolkit.get_tools())

    # ── Slack ──────────────────────────────────────────────────────────────────
    # What: Send messages, read channels, search your Slack workspace
    # Install: pip install langchain-community slack-sdk
    # .env: SLACK_BOT_TOKEN=xoxb-your-token
    # slack_toolkit = SlackToolkit()
    # tools.extend(slack_toolkit.get_tools())

    # ── Notion ─────────────────────────────────────────────────────────────────
    # What: Read and write Notion pages and databases
    # Install: pip install langchain-community notion-client
    # .env: NOTION_TOKEN=secret_your_integration_token
    # notion_toolkit = NotionToolkit()
    # tools.extend(notion_toolkit.get_tools())

    # ==========================================================================
    # SECTION G — MEMORY & STORAGE TOOLS
    # ==========================================================================

    # ── ChromaDB Vector Store (Semantic Memory) ────────────────────────────────
    # What: Stores info as embeddings — agent retrieves past context by meaning
    # Install: pip install langchain chromadb langchain-google-genai
    # No API key needed — stores data locally in a ./memory folder
    #
    # embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    # vectorstore = Chroma(persist_directory="./memory", embedding_function=embeddings)
    # retriever = vectorstore.as_retriever()
    # tools.append(create_retriever_tool(
    #     retriever,
    #     name="memory_search",
    #     description="Search past information, documents, or context stored in memory"
    # ))

    # ── SQL Database ───────────────────────────────────────────────────────────
    # What: Agent can run SQL queries against any database
    # Install: pip install langchain-community sqlalchemy
    # No API key needed for SQLite — just point to your .db file
    # For Postgres: change URI to postgresql://user:pass@host/dbname
    # NOTE: SQLDatabaseToolkit requires an LLM instance. Since we use Gemini directly
    #       (not through LangChain), the easiest approach is to wrap it as a custom function:
    #
    # from sqlalchemy import create_engine, text
    # engine = create_engine("sqlite:///your_database.db")
    # def query_database(sql: str) -> str:
    #     """Run a SQL query against the database and return the results as a string."""
    #     with engine.connect() as conn:
    #         result = conn.execute(text(sql))
    #         rows = result.fetchall()
    #         return "\n".join(str(row) for row in rows)
    # tools.append(query_database)

    # ── MongoDB Chat History ───────────────────────────────────────────────────
    # What: Persists full conversation history to MongoDB across sessions
    # Install: pip install langchain-community pymongo
    # No API key needed for a local MongoDB instance
    # NOTE: This is NOT a callable tool — it works at the session level in agent.py.
    #       To use it, replace self.chat = self.model.start_chat(history=[]) in agent.py
    #       with history loaded from MongoDB using MongoDBChatMessageHistory.
    #
    # from langchain_community.chat_message_histories import MongoDBChatMessageHistory
    # history = MongoDBChatMessageHistory(
    #     connection_string="mongodb://localhost:27017",
    #     session_id="user-session-1"
    # )

    # ==========================================================================
    # SECTION H — COMPOSIO TOOLS (150+ integrations)
    # ==========================================================================

    # ── Composio ───────────────────────────────────────────────────────────────
    # What: Pre-built tools for GitHub, Gmail, Google Calendar, Slack, Notion, and 140+ more
    # Install: pip install composio-core composio-langchain
    # Setup:   composio login
    #          composio add github    (swap for any app you want)
    # .env: COMPOSIO_API_KEY=your_key  (get it at composio.dev)
    #
    # composio_toolset = ComposioToolSet()
    # composio_tools = composio_toolset.get_tools(actions=[
    #     Action.GITHUB_LIST_REPOS,
    #     Action.GITHUB_CREATE_ISSUE,
    #     Action.SLACK_SEND_MESSAGE,
    #     Action.GMAIL_SEND_EMAIL,
    #     Action.GOOGLECALENDAR_CREATE_EVENT,
    #     # See composio.dev for the full list of available actions
    # ])
    # tools.extend(composio_tools)

    # ==========================================================================
    # SECTION I — YOUR CUSTOM TOOLS
    # ==========================================================================
    # Add your own Python functions as tools here.
    # Gemini reads the type hints + docstring to understand what the tool does.
    # The function name becomes the tool name.
    #
    # Example:
    # def get_current_weather(city: str) -> str:
    #     """Get the current weather for a given city name."""
    #     # your weather API call here
    #     return f"Weather in {city}: 22°C, sunny"
    #
    # tools.append(get_current_weather)

    return tools


def get_tool_config():
    """
    Controls how the model decides to use tools.

    Modes:
    - "AUTO"  → model decides when to use tools (recommended for most agents)
    - "ANY"   → model must always use at least one tool per response
    - "NONE"  → tools are disabled (turns agent into a plain chatbot)
    """
    return genai.ToolConfig(
        function_calling_config=genai.FunctionCallingConfig(mode="AUTO")
    )
```

---

## Step 6 — Agent Core (The Level 3 Agentic Loop)

**`agent.py`**

This is the heart of the project. The agent runs four phases for every request:
**Plan → Execute → Reflect → Improve (if needed)**

```python
import google.generativeai as genai
from rich.console import Console

from config import (
    GEMINI_API_KEY,
    MODEL_NAME,
    MAX_AGENT_ITERATIONS,
    VERBOSE,
    REFLECTION_ENABLED,
    MAX_REFLECTION_ATTEMPTS,
)
from skills import build_system_prompt
from tools import get_tools, get_tool_config

console = Console()

genai.configure(api_key=GEMINI_API_KEY)


class GeminiAgent:
    """
    A Level 3 autonomous planning agent powered by Gemini.

    For every user request, the agent:
    1. PLANS    — writes an explicit numbered plan before acting
    2. EXECUTES — works through the plan using tools in an agentic loop
    3. REFLECTS — self-critiques whether the answer fully addressed the request
    4. IMPROVES — if reflection finds gaps, fixes them before responding
    """

    def __init__(self):
        self.system_prompt = build_system_prompt()
        self.tools = get_tools()
        self.tool_config = get_tool_config()

        self.model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            system_instruction=self.system_prompt,
            tools=self.tools,
        )

        self.chat = self.model.start_chat(history=[])

    def _log(self, message: str, style: str = "dim"):
        """Prints internal agent phases and steps when VERBOSE is True."""
        if VERBOSE:
            console.print(f"  [bold {style}]{message}[/bold {style}]")

    def _extract_text(self, response) -> str:
        """Extracts and joins all text parts from a Gemini response."""
        parts = []
        for part in response.candidates[0].content.parts:
            if hasattr(part, "text") and part.text:
                parts.append(part.text)
        return "\n".join(parts).strip()

    def _has_pending_tool_calls(self, response) -> bool:
        """
        Returns True only if the response contains an unresolved custom
        function_call that still needs to be executed and its result returned.

        IMPORTANT: Gemini's native tools (GoogleSearch, CodeExecution, UrlContext)
        execute server-side automatically. Their results are included in the same
        response alongside the final text — they do NOT require another loop
        iteration. Only custom function_call parts need looping.
        """
        for part in response.candidates[0].content.parts:
            if hasattr(part, "function_call") and part.function_call.name:
                return True
        return False

    def _run_loop(self, message: str, max_iterations: int, status_label: str) -> str:
        """
        Shared agentic execution loop used by both the execute and improve phases.
        Sends message, handles tool calls, and returns the first final text answer.
        """
        iteration = 0
        last_response = None

        while iteration < max_iterations:
            iteration += 1
            self._log(
                f"── {status_label} iteration {iteration}/{max_iterations}", "blue"
            )

            with console.status(f"[dim]{status_label}...[/dim]", spinner="dots"):
                last_response = self.chat.send_message(message)

            # Check for final text first.
            # Native tools (Search, Code, URL) return result + final text together.
            final_text = self._extract_text(last_response)
            if final_text:
                return final_text

            # No text yet — check for pending custom function calls.
            # Sending "" lets the SDK append the function result to history
            # and get the next model response automatically.
            if self._has_pending_tool_calls(last_response):
                self._log("⚙  Custom tool called — continuing...", "yellow")
                message = ""
                continue

            # No text and no tool call — nudge the agent forward
            self._log("⚠ Empty response — prompting to continue", "red")
            message = "Please continue and provide your answer."

        self._log(f"⚠ Hit max iterations ({max_iterations})", "red")
        return self._extract_text(last_response) if last_response else ""

    # ──────────────────────────────────────────────────────────────────────────
    # PHASE 1 — PLAN
    # ──────────────────────────────────────────────────────────────────────────

    def _create_plan(self, user_input: str) -> str:
        """
        Ask the agent to create an explicit numbered plan before acting.
        The plan is stored in the conversation history so the agent
        can refer back to it during execution.
        """
        planning_prompt = (
            f"TASK: {user_input}\n\n"
            "Before doing anything, write a numbered step-by-step plan to complete this task. "
            "For each step, state exactly what you will do and which tool (if any) you will use. "
            "Be specific. Output the plan only — do not execute it yet."
        )
        with console.status("[dim]Planning...[/dim]", spinner="dots"):
            response = self.chat.send_message(planning_prompt)
        return self._extract_text(response)

    # ──────────────────────────────────────────────────────────────────────────
    # PHASE 2 — EXECUTE
    # ──────────────────────────────────────────────────────────────────────────

    def _execute(self) -> str:
        """
        Tell the agent to execute its plan step by step.
        Uses the shared agentic loop to handle tool calls.
        """
        execute_prompt = (
            "Now execute your plan step by step. "
            "Use your tools as needed for each step. "
            "When all steps are complete, provide your final answer."
        )
        return self._run_loop(execute_prompt, MAX_AGENT_ITERATIONS, "Executing")

    # ──────────────────────────────────────────────────────────────────────────
    # PHASE 3 — REFLECT
    # ──────────────────────────────────────────────────────────────────────────

    def _reflect(self, user_input: str, answer: str) -> tuple[bool, str]:
        """
        Ask the agent to critically evaluate whether its answer fully
        addressed the original request.

        Returns:
            (True, reflection_text)  if the answer is complete
            (False, reflection_text) if the answer is missing something
        """
        reflection_prompt = (
            f"ORIGINAL REQUEST: {user_input}\n\n"
            f"YOUR ANSWER:\n{answer}\n\n"
            "Critically evaluate: does your answer fully and completely address "
            "the original request?\n"
            "- If YES: write COMPLETE on the first line, then briefly say why\n"
            "- If NO: write INCOMPLETE on the first line, then list exactly "
            "what is missing or needs improvement"
        )
        with console.status("[dim]Reflecting...[/dim]", spinner="dots"):
            response = self.chat.send_message(reflection_prompt)
        reflection_text = self._extract_text(response).strip()
        is_complete = reflection_text.upper().startswith("COMPLETE")
        return is_complete, reflection_text

    # ──────────────────────────────────────────────────────────────────────────
    # PHASE 4 — IMPROVE
    # ──────────────────────────────────────────────────────────────────────────

    def _improve(self, user_input: str, reflection: str) -> str:
        """
        Ask the agent to produce an improved answer based on what
        reflection identified as missing.
        """
        improve_prompt = (
            f"Your previous answer was incomplete. Here is what was missing:\n"
            f"{reflection}\n\n"
            "Please provide a complete improved answer that addresses everything "
            "in the original request. Use your tools again if needed."
        )
        # Use half the main iteration budget for the improvement pass
        return self._run_loop(
            improve_prompt, max(2, MAX_AGENT_ITERATIONS // 2), "Improving"
        )

    # ──────────────────────────────────────────────────────────────────────────
    # MAIN ENTRY POINT
    # ──────────────────────────────────────────────────────────────────────────

    def run(self, user_input: str) -> str:
        """
        Level 3 agentic loop: Plan → Execute → Reflect → Improve (if needed)
        """
        self._log("▶ Level 3 agent started", "cyan")

        # ── Phase 1: Plan ──────────────────────────────────────────────────────
        self._log("📋 Phase 1: Planning", "cyan")
        plan = self._create_plan(user_input)
        if plan and VERBOSE:
            console.print(f"  [dim]{plan}[/dim]")

        # ── Phase 2: Execute ───────────────────────────────────────────────────
        self._log("⚡ Phase 2: Executing", "cyan")
        answer = self._execute()

        if not answer:
            return "I was unable to complete this task. Please try rephrasing your request."

        # ── Phase 3 & 4: Reflect and Improve ──────────────────────────────────
        if REFLECTION_ENABLED:
            for attempt in range(MAX_REFLECTION_ATTEMPTS):
                self._log(
                    f"🔍 Phase 3: Reflecting (attempt {attempt + 1}/{MAX_REFLECTION_ATTEMPTS})",
                    "cyan",
                )
                is_complete, reflection = self._reflect(user_input, answer)

                if is_complete:
                    self._log("✓ Reflection: answer is complete", "green")
                    break

                self._log("⚠ Reflection: answer is incomplete", "yellow")
                if VERBOSE:
                    console.print(f"  [dim]Missing: {reflection}[/dim]")

                self._log("🔧 Phase 4: Improving answer", "cyan")
                improved = self._improve(user_input, reflection)
                if improved:
                    answer = improved

        self._log("✅ Agent run complete", "green")
        return answer

    def reset(self):
        """Clears conversation history and starts a fresh session."""
        self.chat = self.model.start_chat(history=[])
        console.print("[dim]Conversation reset.[/dim]")
```

---

## Step 7 — Main Entry Point (CLI)

**`main.py`**

```python
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule

from agent import GeminiAgent
from config import MODEL_NAME, REFLECTION_ENABLED

console = Console()


def print_banner():
    reflection_status = "on" if REFLECTION_ENABLED else "off"
    console.print(Rule(style="bright_blue"))
    console.print(
        Panel.fit(
            f"[bold bright_blue]Gemini Agent — Level 3[/bold bright_blue]\n"
            f"[dim]Model: {MODEL_NAME}[/dim]\n"
            f"[dim]Mode: Plan → Execute → Reflect ({reflection_status}) → Improve[/dim]\n"
            f"[dim]Edit tools.py to change active tools[/dim]\n"
            f"[dim]Edit skills.py to change agent behavior[/dim]\n\n"
            f"[dim]Commands:  reset — clear history  |  quit — exit[/dim]",
            border_style="bright_blue",
        )
    )
    console.print(Rule(style="bright_blue"))


def main():
    print_banner()
    agent = GeminiAgent()

    while True:
        try:
            console.print()
            user_input = console.input("[bold green]You → [/bold green]").strip()

            if not user_input:
                continue

            if user_input.lower() in ("quit", "exit", "q"):
                console.print("[dim]Goodbye.[/dim]")
                break

            if user_input.lower() == "reset":
                agent.reset()
                continue

            console.print()
            response = agent.run(user_input)

            console.print()
            console.print(Rule("[dim]Agent Response[/dim]", style="dim"))
            console.print(Markdown(response))
            console.print(Rule(style="dim"))

        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted. Type 'quit' to exit.[/dim]")
        except Exception as e:
            console.print(f"[bold red]Error:[/bold red] {e}")


if __name__ == "__main__":
    main()
```

---

## Step 8 — README

**`README.md`**

```markdown
# Gemini Agent — Level 3

A Level 3 autonomous planning agent powered by Gemini.

Unlike a basic chatbot or tool-calling agent, this agent:
1. Creates an explicit plan before acting
2. Executes the plan step by step using tools
3. Reflects on whether the answer fully addressed the request
4. Improves the answer if reflection finds gaps

## Setup

1. Install core dependencies:
   pip install -r requirements.txt

2. Copy .env.example to .env and add your Gemini API key:
   GEMINI_API_KEY=your_key_here

3. Run:
   python main.py

## Customizing

### Change agent behavior → edit `skills.py`
Each section is a separate skill. Add, remove, or reword any section.
Include new sections in the build_system_prompt() list at the bottom.

### Enable or disable tools → edit `tools.py`
See the catalog in GEMINI_AGENT_BUILD.md.
For each tool: pip install the package, uncomment the import, uncomment the block.

### Change model, loop depth, or reflection → edit `config.py`
- MODEL_NAME — swap the Gemini model
- MAX_AGENT_ITERATIONS — how many tool-call loops before forcing an answer
- REFLECTION_ENABLED — set False for faster responses without self-critique
- MAX_REFLECTION_ATTEMPTS — how many times the agent can reflect and improve

## Commands (in chat)
- reset  →  clear conversation history and start fresh
- quit / exit / q  →  close the agent
```

---

## Implementation Notes for Claude Code

**Level 3 architecture — how the four phases connect:**
- Phase 1 (Plan) sends the task and asks for a plan — this is stored in chat history so the agent can refer back to it
- Phase 2 (Execute) tells the agent to now run its plan — the agentic loop handles all tool calls
- Phase 3 (Reflect) asks the agent to judge its own answer honestly — the REFLECTION skill guides this
- Phase 4 (Improve) only runs if reflection found gaps — uses half the iteration budget to avoid over-looping

**Native vs custom tools — the key difference:**
- Native tools (GoogleSearch, CodeExecution, UrlContext) run server-side automatically. Their results arrive in the same response as the final text — `_run_loop` catches this with the text check first
- Custom function tools return a `function_call` part with no text yet — `_has_pending_tool_calls` catches this and loops

**Other notes:**
- `import os` is at the top of `tools.py` — required for any tool that uses `os.getenv` for API keys
- `WikipediaQueryRun` requires a `WikipediaAPIWrapper()` passed in — bare instantiation will error
- `PubMedQueryRun` has a capital M — `PubmedQueryRun` (lowercase m) will error
- `UnstructuredFileLoader` install is `unstructured[all-docs]` not just `unstructured`
- `SQLDatabaseToolkit` requires an LLM instance — wrapped as a plain `query_database` function instead to avoid this dependency
- `rich` handles all terminal output — colors, spinner, markdown rendering
- `skills.py` and `tools.py` are intentionally separate from `agent.py` so you never have to touch the core loop to change behavior or tools
