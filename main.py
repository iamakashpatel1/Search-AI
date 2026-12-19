import os
import certifi
import requests
#1. LOAD API
from dotenv import load_dotenv

#2. PICK THE BRAIN (THE LLM)
from langchain_community.chat_models import ChatOllama

#3. Give it tools(its handd)
from langchain.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults

#4. Get a prompt (Its instructions)
from langchain import hub

#5. Create the agent
from langchain.agents import create_react_agent

#6. Wrap the agent in exacutor (it runs in loop)
from langchain.agents import AgentExecutor

from langchain_core.tools import tool
# Load env variable

os.environ["SSL_CERT_FILE"] = certifi.where()
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")

search_tool = TavilySearchResults(max_results=2,name="search")

@tool
def get_weather_data(city: str) ->str:
    """Fetch current weather information for a given city."""
    
    url = "https://api.apilayer.net/weatherstack/current"
    params = {
        "access_key": "84183ff0df71ffcf577b7aeca2cc42e7",
        "query": city
        }

    response = requests.get(url, params=params)
    data = response.json()

    if "current" not in data:
        return f"Could not fetch weather data for {city}"

    return (
        f"City: {city}\n"
        f"Temperature: {data['current']['temperature']}\n"
        f"weather: {data['current']['weather_descriptions'][0]}\n"
        f"Humidity: {data['current']['humidity']}%"
    )

result = search_tool.invoke("What is the capital of Nepal")
result

# LLM

llm = ChatOllama(
    model="qwen2.5:7b",
    temperature=0
)

response = llm.invoke("what is the capital of usa?")
response

# Prompt
from langchain.prompts import PromptTemplate

prompt = PromptTemplate.from_template("""
You are a helpful research assistant.

Available tools:
{tools}

Tool names: {tool_names}

If you need information, respond using:

Thought: I need more information.
Action: search
Action Input: your search query

If the observation contains the answer,
stop searching and respond using:

Final Answer: your answer

Rules:
- Never repeat a successful search.
- Never generate your own Observation.
- Use only valid tool names.
- Do not repeat the original question.
- Give a Final Answer as soon as enough
  information is available.

Question: {input}

{agent_scratchpad}
Thought:""")

prompt



tools = [search_tool]

# Create agent

agent = create_react_agent(
    llm=llm,
    tools = tools,
    prompt=prompt
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=3,
    max_execution_time=120,
    return_intermediate_steps=True
)

response = agent_executor.invoke({
    "input":(
        "Find the capital Of USA and then "
        "find the it temprature."
    )
})

print(response["output"])