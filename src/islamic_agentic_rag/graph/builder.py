from langgraph.graph import START,END,StateGraph
from islamic_agentic_rag.graph.state import State
from islamic_agentic_rag.graph.context import RuntimeContext
from islamic_agentic_rag.graph.nodes.retrieval_node import retrieval_node
from islamic_agentic_rag.graph.nodes.router_node import router_node
from islamic_agentic_rag.graph.nodes.grade_node import grade_node
from islamic_agentic_rag.graph.nodes.query_rewrite_node import query_rewrite_node
from islamic_agentic_rag.graph.nodes.generate_node import generate_node
from islamic_agentic_rag.graph.routing_conditions import route_after_router , route_after_grade

class GraphBuilder:
    def __init__(self)-> None:
        self.builder = StateGraph(
            state_schema=State,
            context_schema=RuntimeContext
        )

        # nodes:
        self.builder.add_node("router" , router_node)
        self.builder.add_node("retrieval",retrieval_node)
        self.builder.add_node("grade" , grade_node)
        self.builder.add_node("rewrite" , query_rewrite_node)
        self.builder.add_node("generate" , generate_node)


        # edges:
        self.builder.add_edge(START, "router")

        self.builder.add_conditional_edges(
            "router",
            route_after_router,
            {
                "generate": "generate",
                "retrieve": "retrieval",
            },
        )

        self.builder.add_edge("retrieval", "grade")

        self.builder.add_conditional_edges(
            "grade",
            route_after_grade,
            {
                "generate": "generate",
                "rewrite": "rewrite",
            },
        )

        self.builder.add_edge("rewrite", "retrieval")
        self.builder.add_edge("generate", END)

    def build(self):
        return self.builder.compile()

