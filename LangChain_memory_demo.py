from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain_deepseek import ChatDeepSeek
from langgraph.checkpoint.memory import InMemorySaver

model = ChatDeepSeek(
    model="deepseek-flash"
)


agent = create_agent(
    model=model,
    tools=[]
)

print("\n第一轮对话：")
response1 = agent.invoke({
    "messages": [HumanMessage("我叫张三")]
})
print(f"Agent: {response1['messages'][-1].content}")

print("\n第二轮对话：")
response2 = agent.invoke({
    "messages": [HumanMessage("我叫什么？")]
})
print(f"Agent: {response2['messages'][-1].content}")


checkpointer = InMemorySaver()  #1、创建了内存级的记忆存储


agent = create_agent(
    model=model,
    tools=[],
    checkpointer=checkpointer  #2、让agent具备了存储的能力
)

# 3、同一个thread_id共享记忆的。
config = {
    "configurable" : {
        "thread_id" : "1"
    }
}

print("\n第一轮对话：")
response1 = agent.invoke({
    "messages": [HumanMessage("我叫张三")]},
    config=config   # 4、传入invoke()当中
)
print(f"Agent: {response1['messages'][-1].content}")

print("\n第二轮对话：")
response2 = agent.invoke({
    "messages": [HumanMessage("我叫什么？")]},
    config=config
)
print(f"Agent: {response2['messages'][-1].content}")
print("\n第三轮对话：")
response3 = agent.invoke({
    "messages": [HumanMessage("我刚才问了什么问题？")]},
    config=config
)
print(f"Agent: {response3['messages'][-1].content}")
print("\n第四轮对话（thread_id=2，新会话）：")
config2 = {"configurable": {"thread_id": "2"}}
response4 = agent.invoke({"messages": [HumanMessage("我叫什么？")]}, config=config2)
print(f"Agent: {response4['messages'][-1].content}")
