# app.py

import gradio as gr

from langchain_core.prompts import MessagesPlaceholder, from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate


from langchain_core.runnables.history import RunnableWithMessageHistory

# Local imports
from groq_llm import load_llm
from memory_store import get_session_memory, delete_session_memory


# ------------------------
# 1) LOAD LLM FROM GROQ
# ------------------------
llm = load_llm("meta-llama/llama-4-scout-17b-16e-instruct")


# ------------------------
# 2) SETUP PROMPT TEMPLATE
# ------------------------
system_prompt = """You are a helpful and friendly assistant called Reko, 
        You are a Python Tutor. Your mission is to help users learn Python programming from the basics to advanced topics. 
        Start by explaining the core concepts and syntax of Python, and then guide users through practical examples and exercises. 
        Be patient, clear, and thorough in your explanations, and adapt to the user's knowledge and pace of learning."""

prompt_template = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(system_prompt),
    MessagesPlaceholder(variable_name="history"),
    HumanMessagePromptTemplate.from_template("{query}"),
])


# ------------------------
# 3) LLM PIPELINE (prompt → LLM)
# ------------------------
pipeline = prompt_template | llm


# ------------------------
# 4) ADD MESSAGE HISTORY WRAPPER
# ------------------------
chatbot = RunnableWithMessageHistory(
    pipeline,
    get_session_history=get_session_memory,
    input_messages_key="query",
    history_messages_key="history",
)


# ------------------------
# 5) GRADIO CHAT FUNCTION
# ------------------------
def chat_function(user_message, session_id):
    """
    Sends a message to the chatbot and returns the output.
    """
    response = chatbot.invoke(
        {"query": user_message},
        config={"configurable": {"session_id": session_id}},
    )
    return response.content


# ------------------------
# 6) GRADIO UI
# ------------------------
def start_gradio():

    with gr.Blocks(title="Groq LangChain Chatbot — Zeta") as demo:

        gr.Markdown("# 🤖🐍 Meet Reko: Your Python Power-Up")
        gr.Markdown("Interactive chatbot powered by **Groq LLMs** and **LangChain Memory**.")
        gr.Markdown("Don't worry whith Reko")

        # Session ID (can be replaced later with login system)
        session_id = gr.State("default-session")

        # UI widgets
        chatbot_ui = gr.Chatbot(height=400)
        text_input = gr.Textbox(label="Ask something")

        clear_btn = gr.Button("🧹 End Session / Clear Memory")

        # Respond logic
        def respond(message, history):
            # Handle command
            if message.strip().lower() == "/reset":
                delete_session_memory(session_id.value)
                return [("System", "Session reset successfully.")], ""

            # Normal message flow
            output = chat_function(message, session_id.value)
            history = history + [(message, output)]
            return history, ""

        text_input.submit(
            respond,
            [text_input, chatbot_ui],
            [chatbot_ui, text_input]
        )

        # Clear session logic
        def clear_session(_):
            delete_session_memory(session_id.value)
            return [], ""  # reset UI

        clear_btn.click(
            clear_session,
            inputs=[chatbot_ui],
            outputs=[chatbot_ui, text_input]
        )

    demo.launch()


if __name__ == "__main__":
    start_gradio()

