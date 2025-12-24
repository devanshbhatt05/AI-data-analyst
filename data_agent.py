import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time # Required for the "Cooldown" logic
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain_google_genai import ChatGoogleGenerativeAI

# ==========================================
# 1. CONFIGURATION & STYLE
# ==========================================
st.set_page_config(
    page_title="Auto-Analyst Pro",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a "Futuristic/Professional" Look
st.markdown("""
<style>
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .stSidebar {
        background-color: #262730;
    }
    h1, h2, h3 {
        font-family: 'Helvetica Neue', sans-serif;
        font-weight: 700;
        color: #4DB6AC; /* Teal accent */
    }
    .stButton>button {
        background-color: #4DB6AC;
        color: white;
        border-radius: 8px;
        border: none;
        height: 3em;
        width: 100%;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #26A69A;
    }
    .stPlotlyChart {
        background-color: transparent !important;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. BACKEND LOGIC (Gemini Powered)
# ==========================================

class AutoAnalystBackend:
    def __init__(self, api_key):
        self.api_key = api_key
        # UPDATED: Using 'gemini-flash' as requested
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-flash-latest", 
            temperature=0, 
            google_api_key=api_key,
            convert_system_message_to_human=True,
            max_retries=1 
        )
    
    def clean_data(self, df):
        """
        The 'Janitor' Logic: Basic automated cleaning.
        """
        report = []
        
        # 1. Drop Empty Columns
        original_cols = df.shape[1]
        df = df.dropna(axis=1, how='all')
        if df.shape[1] < original_cols:
            report.append(f"Removed {original_cols - df.shape[1]} completely empty columns.")

        # 2. Drop Duplicates
        original_rows = df.shape[0]
        df = df.drop_duplicates()
        if df.shape[0] < original_rows:
            report.append(f"Removed {original_rows - df.shape[0]} duplicate rows.")
            
        # 3. Fill Missing Numeric Values (Simple Imputation)
        num_cols = df.select_dtypes(include=['number']).columns
        for col in num_cols:
            if df[col].isnull().sum() > 0:
                df[col] = df[col].fillna(df[col].mean())
                report.append(f"Filled missing values in '{col}' with mean.")

        return df, report

    def get_agent(self, df):
        """
        Initializes the LangChain Pandas Agent.
        """
        return create_pandas_dataframe_agent(
            self.llm,
            df,
            verbose=True,
            allow_dangerous_code=True,
            # CRITICAL FIX: This allows the AI to recover if it formats the answer wrong
            handle_parsing_errors=True 
        )

# ==========================================
# 3. FRONTEND UI
# ==========================================

def main():
    # --- Sidebar: Configuration ---
    with st.sidebar:
        st.title("🤖 Auto-Analyst V1")
        st.markdown("---")
        
        api_key = st.text_input("Enter Google Gemini API Key", type="password")
        st.caption("Get your free key from: aistudio.google.com")
        
        st.subheader("🔌 Data Source")
        uploaded_file = st.file_uploader("Upload Dataset", type=["xlsx", "csv"])
        
        # --- Sampling Feature for Large Files ---
        st.markdown("---")
        st.subheader("⚡ Performance Mode")
        use_sampling = st.checkbox("Enable Fast Sampling (Recommended for >10k rows)", value=True)
        sample_size = st.slider("Sample Size (Rows)", min_value=1000, max_value=20000, value=5000)

        if st.button("Reset Session"):
            st.session_state.clear()
            st.rerun()

    # --- Main Area ---
    st.title("Autonomous Data Operations Center")
    st.markdown("Welcome. I am your automated data analyst. Upload data to begin.")

    # Initialize Chat History
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # If Data is Available
    if uploaded_file:
        try:
            # 1. Load Data
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            # 2. Apply Sampling (The Optimization)
            if use_sampling and len(df) > sample_size:
                st.warning(f"⚠️ Dataset is large ({len(df)} rows). Using a random sample of {sample_size} rows for speed.")
                df = df.sample(n=sample_size, random_state=42)
            elif len(df) > 20000 and not use_sampling:
                st.warning("⚠️ You are using the full dataset (20k+ rows). Analysis might be slow.")

            # 3. Data Preview & Cleaning Section
            with st.expander("📊 Data Inspector (Click to Expand)", expanded=True):
                st.write("### Active Data Preview")
                st.dataframe(df.head())
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Active Rows:** {df.shape[0]}")
                with col2:
                    st.write(f"**Columns:** {df.shape[1]}")

                if st.button("Run Auto-Clean Protocols"):
                    if api_key:
                        backend = AutoAnalystBackend(api_key)
                        clean_df, logs = backend.clean_data(df)
                        st.session_state['cleaned_df'] = clean_df
                        st.success("Cleaning Complete!")
                        for log in logs:
                            st.info(f"🧹 {log}")
                    else:
                        st.error("Please enter an API Key first.")

            # Use cleaned dataframe if available, otherwise raw
            active_df = st.session_state.get('cleaned_df', df)

            # 4. Chat Interface
            st.divider()
            st.subheader("💬 Analyst Chat")

            # Display chat history
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            # Chat Input
            if prompt := st.chat_input("Ask me anything about your data..."):
                if not api_key:
                    st.error("Please provide a Google API Key in the sidebar.")
                else:
                    # Add user message to history
                    st.session_state.messages.append({"role": "user", "content": prompt})
                    with st.chat_message("user"):
                        st.markdown(prompt)

                    # Generate Response
                    with st.chat_message("assistant"):
                        message_placeholder = st.empty()
                        message_placeholder.markdown("🧠 *Thinking... Analyzing logic...*")
                        
                        try:
                            # Initialize Agent
                            backend = AutoAnalystBackend(api_key)
                            agent = backend.get_agent(active_df)
                            
                            # Explicit instructions for plotting and FORMATTING
                            full_prompt = (
                                f"User Query: {prompt} \n"
                                "Instructions: \n"
                                "1. If asked to plot, use matplotlib or seaborn. \n"
                                "2. Do NOT use plt.show(). Just create the plot object. \n"
                                "3. IMPORTANT: Always finish your thought. \n"
                                "4. End your response with 'Final Answer: [The Answer]'"
                            )
                            
                            # --- SMART RETRY LOGIC FOR FREE TIER ---
                            response = None
                            for attempt in range(3):
                                try:
                                    response = agent.run(full_prompt)
                                    break # Success! Exit loop.
                                except Exception as e:
                                    error_msg = str(e)
                                    # Catch Rate Limit Errors (429)
                                    if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                                        wait_time = 35 # Wait 35s to be safe
                                        message_placeholder.warning(f"⚠️ High Traffic (Rate Limit). Cooling down for {wait_time}s... (Attempt {attempt+1}/3)")
                                        time.sleep(wait_time)
                                    else:
                                        raise e # Real error, crash it
                            
                            if response is None:
                                message_placeholder.error("Failed to get response. The API is too busy right now.")
                            else:
                                # Display Text Response
                                message_placeholder.markdown(response)
                                st.session_state.messages.append({"role": "assistant", "content": response})

                                # Check if a plot was generated in the backend buffer
                                if plt.get_fignums():
                                    fig = plt.gcf()
                                    st.pyplot(fig)
                                    plt.clf() # Clear memory

                        except Exception as e:
                            message_placeholder.error(f"Analysis Failed: {str(e)}")
        except Exception as e:
            st.error(f"File Load Error: {e}")

    else:
        # Empty State
        st.info("👈 Please upload an Excel or CSV file in the sidebar to activate the system.")

if __name__ == "__main__":
    main()