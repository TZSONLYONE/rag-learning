from langchain_core.messages import HumanMessage
from langchain_deepseek import ChatDeepSeek
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

model = ChatDeepSeek(model="deepseek-flash")

checkpointer = InMemorySaver()

agent = create_agent(
    model=model,
    tools=[],
    checkpointer = checkpointer
)

config = {
    "configurable" : {
        "thread_id" : "1"
    }
}

response1 = agent.invoke(
    {
        "messages":[HumanMessage("我叫什么？")]
    },
    config = config
)
print(f"Agent: {response1['messages'][-1].content}")

response2 = agent.invoke(
    {
        "messages":[HumanMessage("我叫小竹")]
    },
    config = config
)
print(f"Agent: {response2['messages'][-1].content}")

response3 = agent.invoke(
    {
        "messages":[HumanMessage("你是谁")]
    },
    config = config
)
print(f"Agent: {response3['messages'][-1].content}")

response4 = agent.invoke(
    {
        "messages":[HumanMessage("我叫什么？")]
    },
    config = config
)
print(f"Agent: {response4['messages'][-1].content}")

