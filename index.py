#!/usr/bin/env python
# coding: utf-8

# In[280]:


import json
import mysql.connector
import streamlit as st
from google import genai
from sentence_transformers import SentenceTransformer


# In[281]:


st.set_page_config(page_title="Praktikum 13 - RAG - Deploy Streamlit", page_icon="💬")
st.title("💬 Tanya Haryo")


# In[282]:


client = genai.Client(api_key="AIzaSyATY_64mYBTWwGmnl1VgOZa6u9rz00GtM8")


# In[283]:


prompt = "Kamu adalah asisten AI yang akan menjawab pertanyaan dengan singkat dalam bahasa indonesia berdasarkan informasi dibawah ini:"


# In[284]:


conn = mysql.connector.connect(
  host = "gateway01.ap-northeast-1.prod.aws.tidbcloud.com",
  port = 4000,
  user = "2DUJgvbHNHmevbr.root",
  password = "i2xmvw1CCUWrdlYm",
  database = "deeplearning",
  ssl_ca = "isrgrootx1.pem",
  ssl_verify_cert = True,
  ssl_verify_identity = True
)


# In[285]:


db = conn.cursor()


# In[286]:


@st.cache_resource
def load_embedder():
    return SentenceTransformer("BAAI/bge-m3")

embedder = load_embedder()


# In[287]:


with st.form("Tanya"):
    q_user = st.text_area("Pertanyaan", max_chars=2000)
    kirim = st.form_submit_button("Kirim")


# In[288]:


if kirim :  

    prompt = "Kamu adalah asisten AI yang akan menjawab pertanyaan dengan detail dalam bahasa indonesia berdasarkan informasi dibawah ini. anda juga akan ekspansi informasi dengan cara riset di google tapi jaga jangan sampai memberikan terlalu banyak informasi agar lebih fokus ke inti pertanyaan. jangan juga terlalu sedikit agar informasi yang diberikan jelas:"

    st.markdown("haryo lagi mikir...")

    q_embedded = embedder.encode(q_user).tolist()

    q_json = json.dumps(q_embedded)

    db.execute("SELECT text, VEC_COSINE_DISTANCE(embedding, %s) AS distance FROM documents ORDER BY distance ASC LIMIT 5", (q_json,))

    docs = db.fetchall()

    for i in docs:
        prompt = prompt + f"\n{i[0]}"

    prompt = prompt + f"\npertanyaannya: {q_user}"

    # st.markdown(f"prompt : {prompt}")

    res = client.interactions.create(model="gemini-3.5-flash-lite", input=prompt)

    st.markdown(f"Kata Haryo : {res.output_text}")



# In[ ]:




