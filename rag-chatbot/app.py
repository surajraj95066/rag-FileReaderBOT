"""
RAG Document Chatbot - Professional Implementation
Tech: LangChain + Ollama Phi3 + FAISS + Streamlit
Author: TCS Prime Interview Project
"""

import streamlit as st
import os
import time
import tempfile
from typing import List
from dotenv import load_dotenv

# Core LangChain imports
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# Document processing
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Model providers
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEndpoint

# Load environment variables
load_dotenv()

# ============================================================================
# CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="📚 RAG Document Chatbot", 
    page_icon="📚",
    layout="wide"
)

# Model configuration
MODEL_CLASS = "ollama"  # "hf_hub", "openai", "ollama"
MODEL_CONFIG = {
    "ollama": {"model": "phi3", "temperature": 0.1},
    "openai": {"model": "gpt-4o-mini", "temperature": 0.1},
    "hf_hub": {"model": "microsoft/DialoGPT-medium", "temperature": 0.1}
}

# ============================================================================
# MODEL PROVIDERS
# ============================================================================

def get_llm(model_class: str) -> ChatOllama | ChatOpenAI | HuggingFaceEndpoint:
    """Initialize LLM based on provider."""
    config = MODEL_CONFIG[model_class]
    
    if model_class == "ollama":
        return ChatOllama(**config)
    elif model_class == "openai":
        return ChatOpenAI(**config)
    elif model_class == "hf_hub":
        return HuggingFaceEndpoint(
            repo_id=config["model"],
            temperature=config["temperature"],
            max_new_tokens=512,
            return_full_text=False
        )

# ============================================================================
# DOCUMENT PROCESSING PIPELINE
# ============================================================================

def process_documents(uploads: List) -> FAISS:
    """
    Convert uploaded PDFs to searchable FAISS vector store.
    
    Steps:
    1. Load PDFs → Extract text + metadata
    2. Split → 1000-token chunks w/ 200 overlap  
    3. Embed → BGE-M3 (1024-dim multilingual)
    4. Index → FAISS MMR retriever (k=3)
    """
    docs = []
    temp_dir = tempfile.TemporaryDirectory()
    
    # Step 1: Load documents
    for file in uploads:
        temp_filepath = os.path.join(temp_dir.name, file.name)
        with open(temp_filepath, "wb") as f:
            f.write(file.getvalue())
        
        loader = PyPDFLoader(temp_filepath)
        docs.extend(loader.load())
    
    # Step 2: Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    splits = text_splitter.split_documents(docs)
    
    # Step 3: Embeddings (BGE-M3: multilingual, 8k context)
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")
    
    # Step 4: Vector store + MMR retriever
    vectorstore = FAISS.from_documents(splits, embeddings)
    vectorstore.save_local('vectorstore/db_faiss')
    
    retriever = vectorstore.as_retriever(
        search_type='mmr',  # Maximal Marginal Relevance
        search_kwargs={'k': 3, 'fetch_k': 4}
    )
    
    return retriever

# ============================================================================
# RAG CHAIN CONFIGURATION
# ============================================================================

def create_rag_chain(model_class: str, retriever) -> create_retrieval_chain:
    """Configure complete RAG pipeline with history awareness."""
    
    # Initialize LLM
    llm = get_llm(model_class)
    
    # Token handling for HF models
    token_s, token_e = "", ""
    if model_class.startswith("hf"):
        token_s, token_e = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>", "<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
    
    # 1. History-aware retriever prompt
    context_prompt = ChatPromptTemplate.from_messages([
        ("system", token_s + """
        Given chat history and follow-up question, reformulate as standalone question.
        Do NOT answer - just reformulate for retrieval.
        """ + token_e),
        MessagesPlaceholder("chat_history"),
        ("human", "Question: {input}")
    ])
    
    # Create history-aware retriever
    history_retriever = create_history_aware_retriever(
        llm=llm, retriever=retriever, prompt=context_prompt
    )
    
    # 2. Q&A prompt (grounded generation)
    qa_prompt = PromptTemplate.from_template(token_s + """
    You are a helpful assistant. Answer using ONLY the provided context.
    
    Question: {input}
    Context: {context}
    
    If answer not in context, say "Not found in document."
    Answer concisely in English.
    """ + token_e)
    
    # 3. QA chain (stuff all context)
    qa_chain = create_stuff_documents_chain(llm, qa_prompt)
    
    # 4. Full RAG chain
    rag_chain = create_retrieval_chain(history_retriever, qa_chain)
    
    return rag_chain

# ============================================================================
# STREAMLIT UI
# ============================================================================

def main():
    st.title("📚 RAG Document Chatbot")
    st.markdown("**Upload PDFs → Ask questions → Get grounded answers**")
    
    # Sidebar: File upload
    uploads = st.sidebar.file_uploader(
        "📁 Upload Documents",
        type=["pdf"],
        accept_multiple_files=True
    )
    
    if not uploads:
        st.info("👈 **Please upload PDF files in the sidebar**")
        st.stop()
    
    # Initialize session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [AIMessage(content="Hi! Upload complete. Ask about your documents!")]
    if "docs_list" not in st.session_state:
        st.session_state.docs_list = None
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    
    # Display chat history
    for message in st.session_state.chat_history:
        if isinstance(message, AIMessage):
            with st.chat_message("AI"):
                st.write(message.content)
        else:
            with st.chat_message("Human"):
                st.write(message.content)
    
    # Chat input
    start_time = time.time()
    user_query = st.chat_input("💭 Ask about your documents...")
    
    if user_query:
        # Add user message
        st.session_state.chat_history.append(HumanMessage(content=user_query))
        
        with st.chat_message("Human"):
            st.markdown(user_query)
        
        with st.chat_message("AI"):
            # Rebuild retriever if new documents
            if st.session_state.docs_list != uploads:
                with st.spinner("🔄 Processing documents..."):
                    st.session_state.docs_list = uploads
                    st.session_state.retriever = process_documents(uploads)
            
            # Create RAG chain
            rag_chain = create_rag_chain(MODEL_CLASS, st.session_state.retriever)
            
            # Generate response
            with st.spinner("🤖 Thinking..."):
                result = rag_chain.invoke({
                    "input": user_query,
                    "chat_history": st.session_state.chat_history
                })
            
            response = result['answer']
            st.markdown(response)
            
            # Show sources
            sources = result['context']
            if sources:
                with st.expander("📖 **Sources**"):
                    for i, doc in enumerate(sources):
                        file = os.path.basename(doc.metadata['source'])
                        page = doc.metadata.get('page', 'Unknown')
                        with st.popover(f"**{file} - Page {page}**"):
                            st.caption(doc.page_content[:1000])
        
        # Add AI response to history
        st.session_state.chat_history.append(AIMessage(content=response))
        
        # Performance metrics
        exec_time = time.time() - start_time
        st.caption(f"⏱️ Response time: {exec_time:.2f}s")

if __name__ == "__main__":
    main()
