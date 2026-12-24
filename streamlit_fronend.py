import streamlit as st

from langgraph_chatbot import chatbot
from langchain_core.messages import HumanMessage

st.set_page_config(page_title="Gemini Chatbot")

st.title("Gemini + LangGraph Chatbot")

config = {"configurable": {"thread_id": "1"}}

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []


# Display previous messages
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.write(message["content"])


user_input = st.chat_input("Type your message...")

if user_input:

    st.session_state["message_history"].append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):

        try:
            with st.spinner("Gemini is thinking..."):

                print("Calling LangGraph...")

                response = chatbot.invoke(
                    {"messages": [HumanMessage(content=user_input)]}, config=config
                )

                print("LangGraph execution completed!")

                ai_message = response["messages"][-1].content

                # Handle Gemini's structured content
                if isinstance(ai_message, list):
                    ai_message = "\n".join(
                        block["text"]
                        for block in ai_message
                        if isinstance(block, dict) and block.get("type") == "text"
                    )

                st.write(ai_message)

                st.session_state["message_history"].append(
                    {"role": "assistant", "content": ai_message}
                )

        except Exception as e:
            st.error(f"Error: {str(e)}")
            print("Chatbot error:", repr(e))
