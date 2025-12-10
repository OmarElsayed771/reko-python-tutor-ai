# memory_store.py

from langchain_core.chat_history import InMemoryChatMessageHistory
# from memory_store import save_session_to_file


# Global dictionary storing chat histories
_chat_sessions = {}


def get_session_memory(session_id: str) -> InMemoryChatMessageHistory:
    """
    Returns the chat history for a session.
    Creates a new memory if the session doesn't exist.
    """
    if session_id not in _chat_sessions:
        _chat_sessions[session_id] = InMemoryChatMessageHistory()
    return _chat_sessions[session_id]


def delete_session_memory(session_id: str):
    """
    Deletes all stored memory for a session.
    Used when user wants to 'end session'.
    """
    if session_id in _chat_sessions:
        del _chat_sessions[session_id]

# def save_session_to_file(session_id: str, filepath: str):
#     """
#     Saves the session messages to a text file.
#     """
#     history = _chat_sessions.get(session_id)
#     if not history:
#         return False

#     with open(filepath, "w", encoding="utf-8") as f:
#         for msg in history.messages:
#             role = msg.type
#             text = msg.content
#             f.write(f"{role.upper()}: {text}\n\n")

#     return True


# def clear_session(_):
#     filepath = f"demo_data/{session_id.value}.txt"
#     save_session_to_file(session_id.value, filepath)

#     delete_session_memory(session_id.value)
#     return [], ""
