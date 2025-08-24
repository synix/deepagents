from deepagents.prompts import TASK_DESCRIPTION_PREFIX, TASK_DESCRIPTION_SUFFIX
from deepagents.state import DeepAgentState
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import BaseTool
from typing_extensions import TypedDict
from langchain_core.tools import tool, InjectedToolCallId
from langchain_core.messages import ToolMessage
from langchain.chat_models import init_chat_model
from typing import Annotated, NotRequired, Any
from langgraph.types import Command

from langgraph.prebuilt import InjectedState


class SubAgent(TypedDict):
    name: str
    description: str
    prompt: str
    tools: NotRequired[list[str]]
    # Optional per-subagent model configuration
    model_settings: NotRequired[dict[str, Any]]


# 从_create_task_tool的实现可以看出, 每个subagent都是一个独立的ReAct agent
# 这里传入的`instructions`就是传给`create_deep_agent()`的`instructions`，也就是用户指令, 只用在了创建`general-purpose`的subagent时作为其system prompt
def _create_task_tool(tools, instructions, subagents: list[SubAgent], model, state_schema):
    # 保存所有的subagents
    # subagent_type -> agent(graph) 

    # 从调用`create_react_agent()`传入`checkpointer=False`可以看出, subagent都是无状态的
    agents = {
        "general-purpose": create_react_agent(model, prompt=instructions, tools=tools, checkpointer=False)
    }

    tools_by_name = {}

    for tool_ in tools:
        if not isinstance(tool_, BaseTool):
            tool_ = tool(tool_)
        tools_by_name[tool_.name] = tool_

    # 缺省是没有subagents的，所以这里暂且跳过
    for _agent in subagents:
        if "tools" in _agent:
            _tools = [tools_by_name[t] for t in _agent["tools"]]
        else:
            _tools = tools
        # Resolve per-subagent model if specified, else fallback to main model
        if "model_settings" in _agent:
            model_config = _agent["model_settings"]
            # Always use get_default_model to ensure all settings are applied
            sub_model = init_chat_model(**model_config)
        else:
            sub_model = model
        agents[_agent["name"]] = create_react_agent(
            sub_model, prompt=_agent["prompt"], tools=_tools, state_schema=state_schema, checkpointer=False
        )

    other_agents_string = [
        f"- {_agent['name']}: {_agent['description']}" for _agent in subagents
    ]

    # 如何理解task tool?

    # task tool从外观和实现来看，就是一个司空见惯的tool,
    # 但是不像普通的tool，它不是简单的调用external API和retrieval system，而是launch一个subagent的(也就是invoke一个agent graph)
    @tool(
        description=TASK_DESCRIPTION_PREFIX.format(other_agents=other_agents_string)
        + TASK_DESCRIPTION_SUFFIX
    )
    async def task(
        description: str,
        subagent_type: str,
        state: Annotated[DeepAgentState, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ):
        if subagent_type not in agents:
            return f"Error: invoked agent of type {subagent_type}, the only allowed types are {[f'`{k}`' for k in agents]}"
        sub_agent = agents[subagent_type]
        state["messages"] = [{"role": "user", "content": description}]
        result = await sub_agent.ainvoke(state)
        # 从这里可以看出, subagent返回的结果, 也就是其state里files和messages的最终值
        return Command(
            update={
                "files": result.get("files", {}),
                "messages": [
                    ToolMessage(
                        result["messages"][-1].content, tool_call_id=tool_call_id
                    )
                ],
            }
        )

    return task
