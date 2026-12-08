import os
import pandas as pd
import streamlit as st
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_google_genai import ChatGoogleGenerativeAI

st.set_page_config(page_title="AI Data Analyst Agent", layout="wide")
st.title("AI CSV & DataFrame Analyst")

# Load API key from Streamlit Secrets or sidebar input
api_key = st.secrets.get("GEMINI_API_KEY") or st.sidebar.text_input(
    "Enter Gemini API Key", type="password"
)

uploaded_files = st.file_uploader(
    "Upload one or more CSV files", type=["csv"], accept_multiple_files=True
)

if uploaded_files and api_key:
    os.environ["GEMINI_API_KEY"] = api_key
    dfs = [pd.read_csv(file) for file in uploaded_files]

    for idx, file in enumerate(uploaded_files):
        with st.expander(f"Preview: {file.name} ({dfs[idx].shape[0]} rows, {dfs[idx].shape[1]} cols)"):
            st.dataframe(dfs[idx].head())

    llm = ChatGoogleGenerativeAI(
        model="models/gemini-3.5-flash-lite",
        temperature=0,
    )

    # Pass a single DataFrame or a list of DataFrames
    data_input = dfs[0] if len(dfs) == 1 else dfs

    agent = create_pandas_dataframe_agent(
        llm,
        data_input,
        agent_type="tool-calling",
        verbose=False,
        allow_dangerous_code=True,
        agent_executor_kwargs={"handle_parsing_errors": True},
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask a question about your dataset..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing data..."):
                response = agent.invoke({"input": prompt})
                output = response["output"]
                # Handle structured content blocks if returned by Gemini
                if isinstance(output, list):
                    output = "".join(
                        block.get("text", "") for block in output if isinstance(block, dict)
                    )
                st.markdown(output)
                st.session_state.messages.append({"role": "assistant", "content": output})
elif not api_key:
    st.info("Add your GEMINI_API_KEY in the sidebar or Streamlit Secrets to start.")