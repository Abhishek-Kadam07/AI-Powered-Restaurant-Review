import streamlit as st
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

# Load model
model = OllamaLLM(model="llama3.2")

template = """
You are a helpful assistant that answers questions about a restaurant based on customer reviews.

Summarize the reviews in a clear and natural way.
Mention overall customer opinion when possible.

Reviews:
{reviews}

Question: {question}
"""


prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

st.title("🍕 AI Restaurant Review Assistant")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

user_input = st.chat_input("Ask questions about the restaurant based on real customer reviews...")

if user_input:
    st.chat_message("user").write(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.spinner("Thinking..."):
        reviews = retriever.invoke(user_input)
        # Convert documents to clean text
        reviews_text = "\n\n".join([doc.page_content for doc in reviews])

        if not reviews:
            result = "I don't have enough information to answer that."
        else:
            result = chain.invoke({
                "reviews": reviews_text,
                "question": user_input
            })

    st.chat_message("assistant").write(result)
    st.session_state.messages.append({"role": "assistant", "content": result})
