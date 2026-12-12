"""Streamlit chat interface.  Run: streamlit run app.py"""
import pandas as pd
import streamlit as st
from src.chatbot import RAGChatbot
from src.retriever import Retriever
from src.llm import PROVIDERS, GROQ_MODELS

try:
    from src.evaluation import run_all_tests, to_markdown, TESTS
    HAS_EVAL = True
except ImportError:
    HAS_EVAL = False

st.set_page_config(page_title="College FAQ RAG Chatbot", page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Loading model and index...")
def get_default_bot():
    return RAGChatbot()


default_bot = get_default_bot()
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("custom_bot", None)
ss.setdefault("custom_name", None)
bot = ss.custom_bot or default_bot


def show_sources(sources):
    if sources:
        with st.expander(f"📚 Retrieved sources ({len(sources)})"):
            for s in sources:
                st.markdown(f"**Record #{s['id']}** · similarity `{s['score']}`  \n"
                            f"**Q:** {s['question']}  \n**A:** {s['answer']}")
    else:
        st.caption("No relevant records retrieved.")


# ============================ SIDEBAR: SETTINGS ============================
with st.sidebar:
    pages = ["💬 Chatbot"] + (["🧪 Test Report"] if HAS_EVAL else [])
    page = st.radio("Page", pages, label_visibility="collapsed")

    st.subheader("⚙️ LLM")
    provider = st.selectbox("Provider", PROVIDERS)
    if provider == "Groq":
        model = st.selectbox("Model", GROQ_MODELS)
    else:
        model = st.text_input("Ollama model name", value="llama3.2")
        st.caption("Needs Ollama running locally (ollama.com).")

    st.subheader("📂 Dataset")
    st.caption(f"Active: {ss.custom_name or 'college_faq.csv (default)'}")
    uploaded = st.file_uploader("Upload your own CSV or JSON", type=["csv", "json"])
    if uploaded is not None:
        try:
            up_df = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_json(uploaded)
            cols = list(up_df.columns)
            q_col = st.selectbox("Question column", cols,
                                 index=cols.index("Question") if "Question" in cols else 0)
            a_col = st.selectbox("Answer column", cols,
                                 index=cols.index("Answer") if "Answer" in cols else min(1, len(cols) - 1))
            if st.button("Use this dataset", use_container_width=True):
                if q_col == a_col:
                    st.error("Choose two different columns.")
                else:
                    with st.spinner("Building index..."):
                        sub = up_df[[q_col, a_col]].copy()
                        sub.columns = ["Question", "Answer"]
                        ss.custom_bot = RAGChatbot(Retriever(df=sub))
                        ss.custom_name = uploaded.name
                        ss.messages = []
                    st.rerun()
        except Exception as e:
            st.error(f"Could not use this file: {e}")
    if ss.custom_bot is not None and st.button("↩️ Reset to default dataset", use_container_width=True):
        ss.custom_bot, ss.custom_name, ss.messages = None, None, []
        st.rerun()

# ============================ PAGE 1: CHATBOT ============================
if page == "💬 Chatbot":
    st.title("🎓 College FAQ Chatbot")
    st.caption("A RAG chatbot: answers only from the supplied dataset. "
               "If the information isn't there, it says so.")

    for m in ss.messages:
        with st.chat_message(m["role"]):
            st.write(m["content"])
            if m["role"] == "assistant":
                show_sources(m.get("sources", []))

    if prompt := st.chat_input("Ask a question about the dataset..."):
        ss.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = bot.ask(prompt, provider=provider, model=model)
            st.write(result["answer"])
            if result["error"]:
                st.error(f"Error details: {result['error']}")
            show_sources(result["sources"])
        ss.messages.append({"role": "assistant", "content": result["answer"], "sources": result["sources"]})

# ============================ PAGE 2: TEST REPORT ============================
else:
    st.title("🧪 Test Report")
    st.caption(f"Runs {len(TESTS)} test cases on the default college dataset with the default Groq model.")
    if st.button("▶️ Run all tests", type="primary"):
        bar = st.progress(0, text="Running tests...")
        ss.test_results = run_all_tests(
            default_bot, lambda i, n: bar.progress(i / n, text=f"Running test {i}/{n}..."))
        bar.empty()

    results = ss.get("test_results")
    if results:
        passed = sum(r["Status"] == "Pass" for r in results)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total tests", len(results))
        c2.metric("Passed", passed)
        c3.metric("Failed", len(results) - passed)
        (st.success if passed == len(results) else st.warning)(
            "✅ All tests passed!" if passed == len(results) else "Some tests failed. See the Status column.")
        df = pd.DataFrame(results)
        st.dataframe(df.style.map(lambda v: "background-color:#d4edda" if v == "Pass"
                                  else ("background-color:#f8d7da" if v == "Fail" else ""),
                                  subset=["Status"]),
                     use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download test_report.md", to_markdown(results),
                           file_name="test_report.md", mime="text/markdown")
    else:
        st.info("Click **Run all tests** to generate the report.")

# ============================ SIDEBAR: CONVERSATION HISTORY ============================
with st.sidebar:
    st.divider()
    st.header("🕘 Conversation History")
    if st.button("🗑️ Clear chat", use_container_width=True):
        ss.messages = []
        st.rerun()
    with st.container(height=300):
        msgs = ss.messages
        pairs = [(msgs[i], msgs[i + 1] if i + 1 < len(msgs) else None) for i in range(0, len(msgs), 2)]
        if not pairs:
            st.caption("No questions yet. Ask something!")
        for n, (q, a) in enumerate(pairs, 1):
            with st.expander(f"{n}. {q['content'][:40]}"):
                st.markdown(f"**You:** {q['content']}")
                if a:
                    st.markdown(f"**Bot:** {a['content']}")