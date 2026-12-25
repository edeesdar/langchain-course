
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain.tools import tool
from langchain_tavily import TavilySearch
from langchain.messages import HumanMessage
from langchain.agents import create_agent 
from pydantic import BaseModel, Field
from typing import List
load_dotenv()
class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    answer: str = Field(description="Thr agent's answer to the query")
    sources: List[Source] = Field(
        default_factory=list, description="List of sources used to generate the answer"
    )

@tool
def search(query: str) -> str:
    """
    
    A tool that searches the web for a given query and returns the results.
    Arguments:
        query: The search query string.
    Returns:
        A string containing the search results.
    """
    search_tool = TavilySearch()
    result = search_tool.run(query)
    return result

llm = ChatOllama(
            temperature=0,
            model="llama3.2:latest"
        )
tools = [TavilySearch()]
    
agent = create_agent(
        model=llm,
        tools=tools,
        response_format=AgentResponse
    )
    
def main():
    print("Hello from langchain-course!")

    information = "My name is Edees. I'm from Kashmir."

    summary_template = "Summarize the following information: {information}"

    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template
    )

    llm = ChatOllama(
        temperature=0,
        model="llama3.2:latest"
    )

    chain = summary_prompt_template | llm

    response = chain.invoke({"information": information})

    print(response.content)

response = agent.invoke({
    "messages": [
        HumanMessage(content="who is edees?"),
    ]
})

print(response["messages"][-1].content)    
print(response)
if __name__ == "__main__":
    main()
