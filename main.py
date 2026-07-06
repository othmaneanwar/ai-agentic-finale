"""Demo: a short scripted conversation with CineBot, plus graph visualization export.

Run with: uv run --active python main.py
Requires Ollama running locally with the llama3.2:3b model pulled.
"""

from langchain.messages import HumanMessage

from graph import build_graph


def chat(agent, config, message: str):
    response = agent.invoke({"messages": [HumanMessage(content=message)]}, config)
    print(f"\nUser : {message}")
    print(f"Bot  : {response['messages'][-1].content}")
    return response


def export_graph_png(agent, path: str = "graph.png"):
    try:
        png_bytes = agent.get_graph().draw_mermaid_png()
        with open(path, "wb") as f:
            f.write(png_bytes)
        print(f"Graph exported to {path}")
    except Exception as e:
        print(f"Graph PNG export skipped (no network access to mermaid.ink): {e}")


if __name__ == "__main__":
    agent = build_graph()
    export_graph_png(agent)

    config = {"configurable": {"thread_id": "demo"}}

    print("=" * 60)
    print("DEMO : CineBot -- Movie RAG Agent")
    print("=" * 60)

    chat(agent, config, "I love sci-fi movies, especially Inception and Interstellar.")
    chat(agent, config, "Who directed Interstellar and when did it come out?")
    chat(agent, config, "Can you recommend something similar to Inception?")
    chat(agent, config, "Based on what you know about me, suggest one more movie and explain why.")
