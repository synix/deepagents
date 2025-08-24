from langgraph.prebuilt.chat_agent_executor import AgentState
from typing import NotRequired, Annotated
from typing import Literal
from typing_extensions import TypedDict


class Todo(TypedDict):
    """Todo to track."""

    content: str  # todo内容
    status: Literal["pending", "in_progress", "completed"] # todo状态，同一时间只有一个todo处于`in_progress`状态


def file_reducer(l, r):
    if l is None:
        return r
    elif r is None:
        return l
    else:
        return {**l, **r}

# deepagents的graph的`state_schema`
# todos: todo列表
# files: 文件系统，key是文件路径，value是文件内容??
class DeepAgentState(AgentState):
    todos: NotRequired[list[Todo]]
    files: Annotated[NotRequired[dict[str, str]], file_reducer]
