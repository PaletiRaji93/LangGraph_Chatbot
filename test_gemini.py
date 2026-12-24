from langgraph_chatbot import chatbot
from langchain_core.messages import HumanMessage

config = {"configurable": {"thread_id": "test-1"}}

print("Sending message to LangGraph...")

response = chatbot.invoke(
    {"messages": [HumanMessage(content="Hello, how are you?")]}, config=config
)

print("\nLangGraph response:")

ai_message = response["messages"][-1]

print(ai_message.content)
print("\nSUCCESS!")
