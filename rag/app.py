import streamlit as st
import requests

st.set_page_config(page_title="CV RAG Assistant", page_icon="💼", layout="centered")

st.title("💼 CV RAG AI Assistant")
st.write("اسأل عن مؤهلات المرشحين والخبرات الموجودة في السير الذاتية")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("كيف يمكنني مساعدتك في فحص الـ CVs اليوم؟"):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("🔍 جاري البحث في قاعدة البيانات وصياغة الرد...")
        
        try:
            response = requests.post(
                "http://127.0.0.1:8000/ask",
                json={"question": prompt, "show_context": False},
                timeout=30
            )
            
            if response.status_code == 200:
                answer = response.json().get("answer", "لم يتم العثور على إجابة.")
                message_placeholder.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            else:
                error_msg = f"❌ خطأ من السيرفر: {response.status_code}"
                message_placeholder.markdown(error_msg)
                
        except requests.exceptions.ConnectionError:
            message_placeholder.markdown("⚠️ عذراً، تعذر الاتصال بسيرفر FastAPI. تأكدي أن السيرفر شغال على Port 8000.")