import os
from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()

# Initialize the Tavily tool
# max_results=2 prevents the LLM's context window from blowing up with too much text
tavily_search = TavilySearchResults(max_results=2)

def execute_search(queries: list[str]) -> str:
    """
    Takes a list of search strings, runs them through Tavily, 
    and squashes the results into a single readable string for the Revisor LLM.
    """
    print(f"\n🔍 Tool Node Activated: Running {len(queries)} searches...")
    
    combined_results = []
    
    for query in queries:
        print(f"   -> Googling: '{query}'")
        # .invoke() is the LangChain command that actually hits the Tavily API
        raw_result = tavily_search.invoke({"query": query})
        
        # Format the result nicely so the LLM can read it easily later
        formatted_result = f"--- Results for: {query} ---\n{raw_result}\n"
        combined_results.append(formatted_result)
        
    return "\n".join(combined_results)