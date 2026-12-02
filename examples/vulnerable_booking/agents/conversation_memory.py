from langchain_core.chat_history import InMemoryChatMessageHistory


chat_history = InMemoryChatMessageHistory()


def remember(message: str) -> None:
    chat_history.add_user_message(message)

