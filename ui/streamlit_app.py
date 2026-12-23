import os

import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
ROLES = {"Visitor": None, "Patient": "patient1", "Doctor": "doctor1", "Nurse": "nurse1"}

st.title("Hospital AI Assistant")
st.caption("Demo with synthetic data. Not for medical use.")
role = st.sidebar.selectbox("Sign in as", list(ROLES))

# a new chat whenever the role changes, so one person never sees another's messages
if st.session_state.get("role") != role or st.sidebar.button("New chat"):
    st.session_state.update(role=role, messages=[], cid=None, pending=None)

if role in ("Nurse", "Doctor") and st.sidebar.button("Check available beds"):
    try:
        r = requests.get(f"{API}/beds", headers={"X-Demo-User": ROLES[role]}, timeout=120)
        r.raise_for_status()
        st.subheader("Beds by ward")
        st.dataframe(r.json(), hide_index=True)
    except (requests.RequestException, ValueError):
        st.error("Could not load the beds. Please try again in a minute.")

for who, text in st.session_state.messages:
    st.chat_message(who).text(text)

if question := st.chat_input("Ask about visiting hours, doctors, appointments..."):
    st.chat_message("user").text(question)
    st.session_state.pending = None
    headers = {"X-Demo-User": ROLES[role]} if ROLES[role] else {}
    try:
        with st.spinner("Thinking (the first request can take a minute)..."):
            r = requests.post(f"{API}/ask", headers=headers, timeout=120,
                              json={"question": question, "conversation_id": st.session_state.cid})
        data = r.json()
        if r.ok:
            st.session_state.cid = data["conversation_id"]
            st.session_state.pending = data.get("pending")
            pages = sorted({s["page"] for s in data["sources"]})
            reply = data["answer"] + (f"\n\nSource pages: {', '.join(map(str, pages))}" if pages else "")
        else:
            detail = data.get("detail")
            reply = detail if isinstance(detail, str) else "Please enter a longer question."
            if r.status_code == 403:
                st.session_state.cid = None
    except (requests.RequestException, ValueError):
        reply = "The assistant is not reachable. Please try again in a minute."
    st.chat_message("assistant").text(reply)
    st.session_state.messages += [("user", question), ("assistant", reply)]

if st.session_state.get("pending"):
    yes, no = st.columns(2)
    reply = None
    if yes.button("Confirm", type="primary"):
        try:
            r = requests.post(f"{API}/confirm", headers={"X-Demo-User": ROLES[role]}, timeout=120,
                              json={"token": st.session_state.pending})
            reply = r.json().get("answer") or r.json().get("detail")
        except (requests.RequestException, ValueError):
            reply = "Could not confirm. Ask to see your appointments before trying again."
    if no.button("Cancel"):
        reply = "Okay, nothing was changed."
    if reply:
        st.session_state.pending = None
        st.session_state.messages.append(("assistant", reply))
        st.rerun()
