import operator
from typing import TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph, END
from task_interface import *
from AI_decision import *


# ========== 1. 定义智能体的状态 ==========
class AgentState(TypedDict):
    user_input: str
    messages: Annotated[Sequence[str], operator.add]
    image_path: str
    video_path: str
    image_path_1: str
    image_path_2: str
    next: str  # ✅ 用于决策流转
    image_type: str


# ========== 2. 构建 LangGraph 工作流 ==========
workflow = StateGraph(AgentState)

workflow.set_entry_point("input_type_decision")
workflow.add_node("input_type_decision", input_type_decision)

workflow.add_conditional_edges(
    "input_type_decision",
    lambda s: s["next"],
    {
        "text": "agent",
        "image": "decision",
        "images": "change_detect",
        "video": "video_decision"
    }
)

workflow.add_node("decision", process_user_input)
workflow.add_conditional_edges(
    "decision",
    lambda s: s["next"],
    {
        "detect": "classify_for_detect",
        "segment": "classify_for_segment",
        "llava": "llava"
    }
)

workflow.add_node("video_decision", video_decision)
workflow.add_conditional_edges(
    "video_decision",
    lambda s: s["next"],
    {
        "track": "track",
        "video_segment": "video_segment"
    }
)

workflow.add_conditional_edges(
    "classify_for_detect",
    lambda s: s["image_type"],
    {
        "world": "detect",
        "visible": "optical_detect",
        "sar": "sar_detect"
    }
)


def segment_route_key(s):
    return [(s["image_type"], s["next"])]


workflow.add_conditional_edges(
    "classify_for_segment",
    segment_route_key,
    {
        ("world", "panorama"): "panorama_segment",
        ("visible", "panorama"): "optical_segment",
        ("sar", "panorama"): "sar_segment",
        ("world", "object"): "segment",
        ("visible", "object"): "optical_segment",
        ("sar", "object"): "sar_segment"
    }
)

workflow.add_node("agent", chat_with_llm)
workflow.add_node("llava", llava_task)
workflow.add_node("detect", detect_objects)
workflow.add_node("optical_detect", optical_detect_objects)
workflow.add_node("sar_detect", SAR_detect_objects)

workflow.add_node("segment", segment_image)
workflow.add_node("optical_segment", optical_segment_objects)
workflow.add_node("sar_segment", SAR_segment_objects)
workflow.add_node("panorama_segment", panorama_segment)
workflow.add_node("video_segment", segment_video)
workflow.add_node("track", track_video)
workflow.add_node("change_detect", change_detect_task)
workflow.add_node("classify_for_detect", classify_for_detect)
workflow.add_node("classify_for_segment", classify_for_segment)

workflow.add_edge("agent", END)
workflow.add_edge("llava", END)
workflow.add_edge("detect", END)
workflow.add_edge("optical_detect", END)
workflow.add_edge("sar_detect", END)
workflow.add_edge("segment", END)
workflow.add_edge("optical_segment", END)
workflow.add_edge("sar_segment", END)
workflow.add_edge("panorama_segment", END)
workflow.add_edge("track", END)
workflow.add_edge("change_detect", END)

# ========== 5. 编译工作流 ==========
app = workflow.compile()
