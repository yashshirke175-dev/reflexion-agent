from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# Import your Brain and your Hands!
from chains import first_responder, revisor
from tool_node import execute_search

# ==========================================
# 1. STATE (The Agent's Memory)
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    draft: any            # Holds your AnswerQuestion Pydantic object
    search_results: str   # Holds the raw text from Tavily
    final_answer: any     # Holds your ReviseAnswer Pydantic object

# ==========================================
# 2. NODES (The Workers)
# ==========================================
def draft_node(state: AgentState):
    print("✍️ Brain: Generating initial draft & self-critique...")
    # Invoke first_responder just like you did in main.py
    draft_list = first_responder.invoke({"message": state["messages"]})
    
    # Return the object to update the State
    return {"draft": draft_list[0]}

def tool_node(state: AgentState):
    print("🔍 Hands: Executing internet search based on critique...")
    queries = state["draft"].search_queries
    # Pass the queries to your Tavily function
    live_data = execute_search(queries)
    
    return {"search_results": live_data}

def revise_node(state: AgentState):
    print("📝 Brain: Revising final answer with live data...")
    # Package the self-critique and the new Google data into a message
    content = (
        f"Critique from previous draft: {state['draft'].reflection}\n\n"
        f"Live Internet Data:\n{state['search_results']}"
    )
    context_message = HumanMessage(content=content)
    
    # Give the revisor the original question PLUS the new context
    messages_for_revisor = state["messages"] + [context_message]
    
    # Invoke the Revisor chain!
    revision_list = revisor.invoke({"message": messages_for_revisor})
    
    return {"final_answer": revision_list[0]}

# ==========================================
# 3. ROUTING EDGE (The Decision Maker)
# ==========================================
def should_continue(state: AgentState):
    # If the LLM generated search queries, route to the tool node
    if state["draft"].search_queries:
        return "search"
    # If it didn't generate queries, skip the search and just end
    return "end"

# ==========================================
# 4. BUILD THE GRAPH
# ==========================================
builder = StateGraph(AgentState)

# Add our 3 worker nodes
builder.add_node("drafter", draft_node)
builder.add_node("searcher", tool_node)
builder.add_node("revisor", revise_node)

# Flow: Start -> Drafter
builder.add_edge(START, "drafter")

# Flow: Drafter -> (Decision) -> Searcher OR End
builder.add_conditional_edges(
    "drafter",
    should_continue,
    {
        "search": "searcher",
        "end": END
    }
)

# Flow: Searcher -> Revisor
builder.add_edge("searcher", "revisor")
# Flow: Revisor -> End
builder.add_edge("revisor", END)

# Compile the Graph!
graph = builder.compile()

# ==========================================
# 5. EXECUTION 
# ==========================================
if __name__ == "__main__":
    print("🚀 Starting Reflexion Agent Loop...\n")
    
    question = (
        "write about Ai-powered soc / autonomous soc problem domain, "
        "list startups that are working on this problem and raised capital."
    )
    
    # Kick off the state machine!
    final_state = graph.invoke(
        {"messages": [HumanMessage(content=question)]}
    )
    
    # Print the final result stored in the state
    print("\n=========================================")
    print("✅ FINAL REVISED ANSWER:")
    print("=========================================")
    print(final_state["final_answer"].answer)
    
    print("\n=========================================")
    print("🤔 FINAL REFLECTION (Did I miss anything else?):")
    print("=========================================")
    print(final_state["final_answer"].reflection)