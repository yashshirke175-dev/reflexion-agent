from pydantic import BaseModel, Field
from typing import List

class AnswerQuestion(BaseModel):
    """Answer the user's question, reflect on the answer, and provide search queries."""
    
    answer: str = Field(
        description="The detailed answer to the user's question."
    )
    reflection: str = Field(
        description="A strict text string where you reflect on and critique your own answer to identify gaps."
    )
    search_queries: List[str] = Field(
        description="A strict list of strings. Provide 2-3 search queries to research more information. Example: ['query 1', 'query 2']"
    )
class ReviseAnswer(BaseModel):
    """Revise your original answer using the new search information and critique."""
    
    answer: str = Field(
        description="The final revised answer. You MUST include a 'References' section at the bottom citing your sources."
    )
    reflection: str = Field(
        description="A strict text string where you reflect on your new answer to identify any remaining gaps."
    )
    search_queries: List[str] = Field(
        description="A strict list of strings. Provide 1-2 new search queries if more research is still needed. Example: ['new query 1']"
    )