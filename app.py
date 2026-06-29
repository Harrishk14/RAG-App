import os

import streamlit as st
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS


# -------------------------------------------------------
# Load Environment Variables
# -------------------------------------------------------
load_dotenv()

def load_css(file_name):
    with open(file_name) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True,
        )

load_css("styles.css")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    st.error("OPENAI_API_KEY not found in environment variables.")
    st.stop()




# -------------------------------------------------------
# Streamlit Page Configuration
# -------------------------------------------------------
st.set_page_config(
    page_title="PDF RAG Chat",
    page_icon="📄",
    layout="wide"
)

st.title("📄 PDF Question Answering using RAG")


# -------------------------------------------------------
# Session State
# -------------------------------------------------------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "processed_file" not in st.session_state:
    st.session_state.processed_file = None


# -------------------------------------------------------
# Upload PDF
# -------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload a PDF",
    type=["pdf"]
)


# -------------------------------------------------------
# Process PDF
# -------------------------------------------------------
if uploaded_file is not None:

    # Prevent rebuilding for same PDF
    if st.session_state.processed_file != uploaded_file.name:

        with open(uploaded_file.name, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.spinner("Processing PDF..."):

            loader = PyPDFLoader(uploaded_file.name)
            documents = loader.load()

            if len(documents) == 0:
                st.error("No readable content found in PDF.")
                st.stop()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            chunks = splitter.split_documents(documents)

            if len(chunks) == 0:
                st.error("Unable to create text chunks.")
                st.stop()

            embeddings = OpenAIEmbeddings()

            vector_store = FAISS.from_documents(
                chunks,
                embeddings
            )

            st.session_state.vector_store = vector_store
            st.session_state.processed_file = uploaded_file.name

        st.success("PDF processed successfully!")


# -------------------------------------------------------
# Disable Question Box Until Ready
# -------------------------------------------------------
question = st.text_input(
    "Ask a question about your PDF",
    disabled=st.session_state.vector_store is None
)


# -------------------------------------------------------
# Ask Questions
# -------------------------------------------------------
if question:

    retriever = st.session_state.vector_store.as_retriever(
        search_kwargs={"k": 4}
    )

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template(
        """
You are a helpful assistant.

Answer ONLY using the provided context.

If the answer cannot be found in the context,
say:

"I couldn't find that information in the uploaded PDF."

Context:
{context}

Question:
{question}
"""
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    with st.spinner("Generating answer..."):
        answer = chain.invoke(question)

    st.subheader("Answer")
    st.write(answer)