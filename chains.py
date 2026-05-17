import datetime
from dotenv import load_dotenv

load_dotenv()

# CORRECTED: jasonOutputToolsParser -> JsonOutputToolsParser
# CORRECTED: PydanticToolsparser -> PydanticToolsParser
from langchain_core.output_parsers.openai_tools import (
    JsonOutputToolsParser,
    PydanticToolsParser
)

# CORRECTED: HumanMessages -> HumanMessage (Singular)
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

# ADDED: You need to import AnswerQuestion for the tools parameter to work
from schemas import AnswerQuestion, ReviseAnswer

llm = ChatOpenAI(
    # This automatically finds an online, free model that supports tool-calling!
    model="openrouter/free",
    base_url="https://openrouter.ai/api/v1"
)

# CORRECTED: Updated to match the proper import names
parser = JsonOutputToolsParser(return_id=True)
parser_pydantic = PydanticToolsParser(tools=[AnswerQuestion])
parser_pydantic_revisor = PydanticToolsParser(tools=[ReviseAnswer])

actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            # CORRECTED: Fixed typos in prompt ({timre} -> {time}, serve to maximum -> maximize, ti -> to)
            """you are an expert researcher.
    current time: {time}
    1. {first_instruction}
    2. reflect and critique your answer, serve to maximize improvement.
    3. recommend search queries to research information and improve answer.
    CRITICAL: You must use the AnswerQuestion tool. Make sure search_queries is formatted as an actual JSON array/list of strings."""
        ),
        MessagesPlaceholder(variable_name="message"),
        ("system", "answer the user's question using required format."),
    ]
).partial(
    time=lambda: datetime.datetime.now().isoformat(),
)

first_responder_prompt_template = actor_prompt_template.partial(
    first_instruction="answer the question in 300 words."
)

first_responder = (
    first_responder_prompt_template 
    | llm.bind_tools(tools=[AnswerQuestion], tool_choice="AnswerQuestion")
    | parser_pydantic
)


revise_instruction = "revise your previous answer using new information you use previous critique to add important information. add references section to the bottom of the answer like 1]https://example.com 2]https://example.com , you can use previous critique to remove superfluous "

revisor = (
    actor_prompt_template.partial(first_instruction=revise_instruction) 
    | llm.bind_tools(tools=[ReviseAnswer], tool_choice="ReviseAnswer")
    | parser_pydantic_revisor
)
