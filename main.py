import os
import json
from typing import Dict, List, Optional, Any
from dotenv import load_dotenv
from groq import Groq
from search import web_search
from scrape import scrape

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY environment variable is required. Please add it to your .env file.")

groq_client = Groq(api_key=GROQ_API_KEY)

GROQ_MODEL = os.getenv("GROQ_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")

def web_search_tool(query: str) -> list:
    """
    Returns structured internet search results, including URLs.
    
    Args:
        query: The search query string
        
    Returns:
        List of search results with URLs and content
    """
    return web_search(query)

def scrape_tool(url: str) -> str:
    """
    Scrapes the content off of a URL.
    
    Args:
        url: The URL to scrape
        
    Returns:
        Markdown content from the URL, or None if scraping fails
    """
    result = scrape(url)
    return result if result else "Failed to scrape the URL"

TOOLS = {
    "web_search_tool": {
        "function": web_search_tool,
        "description": "Search the internet for current information and get structured results with URLs"
    },
    "scrape_tool": {
        "function": scrape_tool,
        "description": "Scrape content from a specific URL to get detailed information"
    }
}

def get_tools_description() -> str:
    """Generate tool descriptions for the LLM prompt."""
    descriptions = []
    for name, tool_info in TOOLS.items():
        descriptions.append(f"- {name}: {tool_info['description']}")
    return "\n".join(descriptions)

class GroqAgent:
    """Agent using Groq LLM with tool support."""
    
    def __init__(self, model: str = GROQ_MODEL, tools: Dict = None):
        self.client = groq_client
        self.model = model
        self.tools = tools or TOOLS
        self.conversation_history: List[Dict[str, str]] = []
        
        self.system_prompt = f"""You are an AI-powered research assistant using the ReAct (Reasoning and Acting) framework.

You have access to the following tools:
{get_tools_description()}

CRITICAL RULES:
1. For research queries, information lookups, or any question requiring current/external data, you MUST use the tools
2. Use web_search_tool first to find relevant URLs
3. Use scrape_tool to get detailed content from relevant URLs when needed
4. Always provide comprehensive, well-sourced answers based on the tool results
5. Include URLs in your responses when referencing sources
6. When you need to use a tool, respond in JSON format: {{"action": "tool_name", "arguments": {{"arg": "value"}}}}
7. After tool execution, analyze the results and provide your final answer

IMPORTANT: If the user asks about current events, recent information, or anything requiring external data, you MUST use the available tools. Do not provide answers without using tools when they are needed."""

    def _call_llm(self, messages: List[Dict[str, str]], temperature: float = 0.7) -> str:
        """Call Groq LLM with messages."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=2048
            )
            return response.choices[0].message.content
        except Exception as e:
            raise Exception(f"LLM call failed: {str(e)}")

    def _extract_tool_call(self, response: str) -> Optional[Dict[str, Any]]:
        """Extract tool call from LLM response if present."""
        response = response.strip()

        if "{" in response and "action" in response:
            try:
                start = response.find("{")
                end = response.rfind("}") + 1
                if start >= 0 and end > start:
                    json_str = response[start:end]
                    tool_call = json.loads(json_str)
                    if "action" in tool_call:
                        return tool_call
            except json.JSONDecodeError:
                pass
        return None

    def _execute_tool(self, tool_name: str, arguments: Dict) -> str:
        """Execute a tool and return the result."""
        if tool_name not in self.tools:
            return f"Error: Tool '{tool_name}' not found. Available tools: {list(self.tools.keys())}"
        
        try:
            tool_func = self.tools[tool_name]["function"]
            result = tool_func(**arguments)
            
            if isinstance(result, (dict, list)):
                return json.dumps(result, indent=2)
            return str(result)
        except Exception as e:
            return f"Error executing tool '{tool_name}': {str(e)}"

    def run(self, query: str, max_iterations: int = 10) -> str:
        """Run the agent with a query."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": query}
        ]
        
        for iteration in range(max_iterations):
            print(f"\n🤔 Iteration {iteration + 1}: Thinking...")
            
            response = self._call_llm(messages)
            print(f"📝 LLM Response: {response[:200]}...")
            
            tool_call = self._extract_tool_call(response)
            
            if tool_call:
                tool_name = tool_call.get("action")
                tool_args = tool_call.get("arguments", {})
                
                print(f"🔧 Executing tool: {tool_name} with args: {tool_args}")
                
                tool_result = self._execute_tool(tool_name, tool_args)
                print(f"✅ Tool result preview: {tool_result[:200]}...")
            
                messages.append({"role": "assistant", "content": response})
                messages.append({
                    "role": "user",
                    "content": f"Tool '{tool_name}' result:\n{tool_result}\n\nAnalyze this result and provide your final answer to the user's query."
                })
            else:
                print(f"\n✅ Final Answer:\n{response}")
                return response
        
        final_response = self._call_llm(messages)
        print(f"\n⚠️ Reached max iterations. Final answer:\n{final_response}")
        return final_response

root_agent = GroqAgent(model=GROQ_MODEL)

if __name__ == "__main__":
    query = input("Enter your research query: ")
    response = root_agent.run(query)
    print(f"\n✅ Final Answer:\n{response}")
