import streamlit as st
from ask import ask

st.set_page_config(page_title="MedInfo Assistant", page_icon="🩺")

st.markdown("""
<style>
.stApp { background: #ffffff; }
h1 { color: #0369A1; }
[data-testid="stChatMessage"] { background: #F0F9FF; border-radius: 12px; }
.src a { color: #0284C7; text-decoration: none; }
.note { color: #64748B; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

st.title("🩺 MedInfo Assistant")
st.caption("Answers come only from a knowledge base of 149 Simple English Wikipedia health articles.")
st.markdown('<p class="note">General information only, not a medical diagnosis. '
            'See a doctor for personal concerns.</p>', unsafe_allow_html=True)

if "shown" not in st.session_state:
    st.session_state.shown = []

for m in st.session_state.shown:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            links = " · ".join(f"[{t}]({u})" for t, u in m["sources"])
            st.markdown(f'<span class="src">Sources: {links}</span>', unsafe_allow_html=True)

q = st.chat_input("e.g. What causes malaria?")
if q:
    st.session_state.shown.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            answer, sources = ask(q)
        st.markdown(answer)
        if sources:
            links = " · ".join(f"[{t}]({u})" for t, u in sources)
            st.markdown(f'<span class="src">Sources: {links}</span>', unsafe_allow_html=True)
    st.session_state.shown.append({"role": "assistant", "content": answer, "sources": sources})