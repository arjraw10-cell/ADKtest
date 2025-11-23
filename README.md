AI-powered research tool using Tavily Search and Groq-hosted LLaMA models.
This is an AI agent with tool-based agentic logic using Groq for LLM inference.
Given a question, the agent:
1. Searches the web using Tavily
2. Scrapes content using Firecrawl when needed
3. Uses Groq-hosted LLaMA models (3.3 or 4) to process and summarize findings
4. Returns a concise, structured report

Initial Setup:
Create a new file ".env" with no name, only the file extension.
Add your API keys as environment variables:
- TAVILY_API_KEY: Your Tavily API key for web search
- FIRECRAWL_API_KEY: Your Firecrawl API key for web scraping
- GROQ_API_KEY: Your Groq API key (required for LLaMA models)
- GROQ_MODEL: (Optional) Model name, defaults to "llama-3.3-70b-versatile"

Available Groq Models:
- "llama-3.3-70b-versatile" (default) - LLaMA 3.3 70B model
- "llama-4-scout-17b-16e-instruct" - LLaMA 4 Scout model
- "llama-3.1-70b-versatile" - LLaMA 3.1 70B model
- "llama-3.1-8b-instant" - LLaMA 3.1 8B model (faster, smaller)

How to Run
```powershell
py -m pip install -r requirements.txt
py main.py