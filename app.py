import streamlit as st
from langchain_core.messages import HumanMessage
from agent_graph import gurukul_maths_graph
import re

# પેજ સેટઅપ
st.set_page_config(
    page_title="સ્માર્ટ ગુરુકુળ - Maths AI",
    page_icon="📐",
    layout="centered"
)

# ગુજરાતી ફોન્ટ અને સમીકરણો માટે ક્લીન CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Gujarati:wght@400;600;700&display=swap');
    
    html, body, [class*="css"], .stMarkdown {
        font-family: 'Noto Sans Gujarati', sans-serif;
    }
    .main-header {
        text-align: center;
        padding: 10px;
        background: linear-gradient(90deg, #1E3A8A, #3B82F6);
        color: white;
        border-radius: 10px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h2>📐 સ્માર્ટ ગુરુકુળ - ગણિત માર્ગદર્શક</h2>
    <p>NCERT / GSEB ગણિતના પ્રશ્નો અને પગલાવાર ઉકેલ</p>
</div>
""", unsafe_allow_html=True)

# સાઈડબાર સેટિંગ્સ
with st.sidebar:
    st.header("⚙️ સેટિંગ્સ")
    selected_class = st.selectbox(
        "ધોરણ પસંદ કરો:",
        ["class_9", "class_10", "class_11", "class_12"],
        format_func=lambda x: f"ધોરણ {x.split('_')[1]}"
    )
    if st.button("🗑️ ચેટ સાફ કરો"):
        st.session_state.messages = []
        st.rerun()

# ચેટ હિસ્ટ્રી મેનેજમેન્ટ
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# યુઝર ઇનપુટ
if user_prompt := st.chat_input("તમારો ગણિતનો પ્રશ્ન અહીં લખો..."):
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("ગણતરી અને સ્ટેપ્સ તૈયાર થઈ રહ્યા છે..."):
            try:
                # Graph રન કરો
                result = gurukul_maths_graph.invoke({
                    "messages": [HumanMessage(content=user_prompt)],
                    "class_level": selected_class
                })
                
                response_text = result.get("final_response", "કોઈ જવાબ મળ્યો નથી.")
                
                # Streamlit માટે LaTeX ફિક્સ
                # ઘણીવાર LLM \[ \] અથવા \( \) વાપરે છે તેને $ માં કન્વર્ટ કરો
                clean_text = response_text.replace(r"\[", "$$").replace(r"\]", "$$")
                clean_text = clean_text.replace(r"\(", "$").replace(r"\)", "$")
                
                st.markdown(clean_text)
                st.session_state.messages.append({"role": "assistant", "content": clean_text})
                
            except Exception as e:
                err = f"⚠️ પ્રોસેસિંગમાં ભૂલ આવી: {e}"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})