# ============================================================
# 带记忆的命令行问答助手（短期记忆 + 消息裁剪）
# 功能：
#   1. 在终端里一直聊，同一个会话（thread_id）里能记住前面说过的话
#   2. 输入 new 换一个新会话：thread_id 加 1，之前的记忆就看不到了
#   3. 输入 exit 退出；同一个会话只在内存里，程序一关就忘
#   4. 挂了一个 before_model 钩子：消息太多时只留“第 1 条 + 最近 4 条”，
#      防止上下文无限变长（裁剪规则可以自己改，见 trim_messages）
# 运行：
#   F:\develop\miniforge3\envs\rag-env\python.exe LangChain_memory_cli.py
# ============================================================

# ---------- 1. 导入要用到的类 / 函数 ----------
from langchain_core.messages import HumanMessage              # 用户发的消息
from langchain_deepseek import ChatDeepSeek                  # DeepSeek 模型（key 从系统环境变量 DEEPSEEK_API_KEY 自动读）
from langchain.agents import create_agent, AgentState        # 创建 agent；AgentState 是 state 的类型标注
from langchain.agents.middleware import before_model         # 钩子装饰器：每次“调模型之前”执行
from langchain.messages import RemoveMessage                 # 删除指令：告诉框架删掉哪条消息
from langgraph.graph.message import REMOVE_ALL_MESSAGES      # 特殊 id：一次清空 messages 列表
from langgraph.checkpoint.memory import InMemorySaver        # 内存版记忆存储器（进程关闭就没了）
from langgraph.runtime import Runtime                        # 运行时信息的类型标注（本例没用到）
from typing import Any                                       # 类型标注用


# ---------- 2. 创建模型 ----------
# 用 deepseek-flash 就够了；每次调用模型都在花钱，别写死循环狂调
model = ChatDeepSeek(model="deepseek-flash")


# ---------- 3. 自定义中间件：消息裁剪 ----------
# @before_model 给函数贴标签：每次调用模型之前，框架会自动先执行这个函数
# 参数：
#   state   —— 当前的完整状态，state["messages"] 就是整份历史消息列表
#   runtime —— 运行时信息（本例用不上，照写即可）
# 返回值：
#   None    —— 表示“这次不改 state”，消息原样给模型看
#   dict    —— 表示“按这个 dict 更新 state”，下面返回的是新的 messages 列表
@before_model
def trim_messages(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    messages = state["messages"]

    # 消息不超过 5 条：不裁，返回 None
    # （第 1 轮后 2 条、第 2 轮后 4 条、第 3 轮后 6 条……超过 5 条才会开始裁）
    if len(messages) <= 5:
        return None

    # 永远保留第 1 条：通常是开场自报家门（比如“我叫小竹”），丢了模型就不知道你是谁
    first_message = messages[0]

    # 再保留最近 4 条：保证最近的上下文还在
    recent_messages = messages[-4:]

    # 返回的 {"messages": [...]} 不是“整个列表”，而是“更新指令”：
    #   1) RemoveMessage(id=REMOVE_ALL_MESSAGES) 先让框架把旧消息全部清空
    #   2) 后面跟上的消息再按顺序装回去 —— 等于把列表整体替换成“第 1 条 + 最近 4 条”
    # 注意顺序不能反：先清空，后装入
    return {
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            first_message,
            *recent_messages,   # * 号把列表拆开，逐条放进 messages 里
        ],
    }


# ---------- 4. 创建 agent ----------
# InMemorySaver：把每个 thread 的消息历史存在内存里（进程结束就丢）
checkpointer = InMemorySaver()

agent = create_agent(
    model=model,
    tools=[],                    # 今天学的是记忆，不需要工具
    middleware=[trim_messages],  # 把上面的裁剪函数挂到 agent 上，不挂就不生效
    checkpointer=checkpointer,   # 加上记忆能力，配合下面 config 里的 thread_id 使用
)


# ---------- 5. 交互式命令行 ----------
# 从 thread_id="1" 开始；输入 new 会变成 "2"、"3"……
thread_id = "1"

print("带记忆的命令行助手（输入 new 换一个新会话，输入 exit 退出）")

while True:  # 死循环：一直读用户输入，直到 exit / Ctrl+C
    # 读一行输入并去掉首尾空格。
    # 用 try/except 包住：Ctrl+C 会抛 KeyboardInterrupt，输入流结束会抛 EOFError，
    # 捕获后正常退出，不打印一大段红色报错
    try:
        text = input("\n你: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n已退出")
        break

    # 空行：什么都不做，直接进入下一轮
    if not text:
        continue

    # 输入 exit：跳出 while 循环，程序结束（InMemorySaver 里的记忆也随之消失）
    if text.lower() == "exit":
        print("已退出")
        break

    # 输入 new：换一个新会话。thread_id 变了，之前的消息就看不到了；
    # continue 表示这一轮到此为止，不把 "new" 发给模型
    if text.lower() == "new":
        thread_id = str(int(thread_id) + 1)   # "1" -> "2" -> "3" ...
        print(f"已切换到新会话（thread_id={thread_id}）")
        continue

    # 普通消息：每轮都按“当前的 thread_id”构造 config，再调用 agent
    # 同一个 thread_id -> 共享同一份历史；换了 thread_id -> 从空白开始
    config = {"configurable": {"thread_id": thread_id}}
    response = agent.invoke(
        {"messages": [HumanMessage(text)]},   # 把用户这句话包成 HumanMessage 放进 messages
        config=config,
    )

    # invoke 返回的是这次执行完后的 state，response["messages"] 是整份消息列表，
    # 最后一条 [-1] 就是模型刚刚的回复，.content 是回复的文字内容
    print(f"Agent: {response['messages'][-1].content}")
