# app.py
# -*- coding: utf-8 -*-
import os
import re
import json
import hashlib
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
from rank_bm25 import BM25Okapi

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings


# =========================
# 設定
# =========================
@dataclass
class AppConfig:
    excel_path: str = "daily_reports.xlsx"
    sheet_name: str = "Sec2 訪問記録 (5)" # 読み込み時シート
    persist_dir: str = "./chroma_db"
    collection_name: str = "sales_reports"

    # モデル設定（ここを間違うと検索できません）
    #llm_model: str = "gemma3:12b"
    llm_model: str = "qwen2.5:7b"
    embed_model: str = "nomic-embed-text" 

    # RAG取得関連
    rag_k: int = 12
    rag_fetch_k: int = 60
    mmr_lambda: float = 0.5
    cap_field: str = "visitor"
    cap_per_value: int = 3

CFG = AppConfig()

# =========================
# ユーティリティ
# =========================
def safe_str(x: Any) -> str:
    return str(x).strip() if x is not None else ""

def to_iso_date(x: Any) -> str:
    dt = pd.to_datetime(x, errors="coerce")
    return dt.strftime("%Y-%m-%d") if not pd.isna(dt) else ""

def to_ym(iso_date: str) -> str:
    return iso_date[:7] if iso_date and len(iso_date) >= 7 else ""

def amount_bucket(v: Any) -> str:
    try:
        n = float(v)
    except:
        return "unknown"
    if n <= 0: return "0"
    if n < 1_000_000: return "1-99万"
    if n < 5_000_000: return "100-499万"
    return "500万+"

def bigram_tokenize(text: str) -> List[str]:
    t = re.sub(r"\s+", "", text)
    if len(t) <= 1: return [t] if t else []
    return [t[i:i+2] for i in range(len(t)-1)]

# =========================
# データ読み込み
# =========================
@st.cache_data(show_spinner=False)
def load_excel_data():
    df = pd.read_excel(CFG.excel_path, sheet_name=CFG.sheet_name)
    # 補助列の作成
    df["_visit_dt"] = pd.to_datetime(df.iloc[:, 4], errors="coerce") # 4列目が訪問日想定
    df["_visit_iso"] = df["_visit_dt"].apply(to_iso_date)
    df["_visit_ym"] = df["_visit_iso"].apply(to_ym)
    # 必要な列の文字列化
    target_cols = {0:"訪問者", 1:"顧客名", 7:"内容", 8:"分類", 9:"訪問目的"}
    for idx, name in target_cols.items():
        if idx < len(df.columns):
            df[name] = df.iloc[:, idx].astype(str).fillna("").str.strip()
    return df

# =========================
# 検索・AIエンジン
# =========================
@st.cache_resource
def get_resources():
    llm = Ollama(model=CFG.llm_model, temperature=0)
    embeddings = OllamaEmbeddings(model=CFG.embed_model)
    vs = Chroma(
        persist_directory=CFG.persist_dir,
        embedding_function=embeddings,
        collection_name=CFG.collection_name
    )
    return llm, vs

def hybrid_retrieve(query, vs, bm25, bm25_metas, where, k_final):
    # ベクトル検索
    vec_docs = vs.max_marginal_relevance_search(
        query, k=k_final, fetch_k=40, lambda_mult=CFG.mmr_lambda, filter=where
    )
    # BM25検索（キーワード補助）
    q_tokens = bigram_tokenize(query)
    bm_scores = bm25.get_scores(q_tokens)
    bm_top_idx = sorted(range(len(bm_scores)), key=lambda i: bm_scores[i], reverse=True)[:5]
    
    # 簡易統合（重複排除）
    existing_ids = {d.metadata.get("doc_id") for d in vec_docs}
    return vec_docs # 今回はシンプルにベクトルをメイン、必要に応じてBM25拡張

def answer_with_rag(llm, query, docs):
    context = ""
    for i, d in enumerate(docs, start=1):
        m = d.metadata
        context += f"[S{i}] {m.get('visit_date')} {m.get('customer')} {m.get('visitor')}\n{d.page_content}\n\n"
    
    prompt = f"以下の日報データに基づいて質問に答えてください。\n\n【データ】\n{context}\n\n質問：{query}"
    return llm.invoke(prompt)

# =========================
# メイン画面
# =========================
def main():
    st.set_page_config(page_title="日報AI分析", layout="wide")
    st.title("📂 営業日報 AIアシスタント")

    if not os.path.exists(CFG.persist_dir):
        st.error("データベースが見つかりません。先に ingest.py を実行してください。")
        st.stop()

    df = load_excel_data()
    llm, vs = get_resources()

    # BM25準備
    corpus = [bigram_tokenize(str(row)) for row in df["内容"]]
    bm25 = BM25Okapi(corpus)
    bm25_metas = [{"row_id": i} for i in range(len(df))]

    # サイドバー：フィルタ
    st.sidebar.header("絞り込み設定")
    visitor_list = ["(全て)"] + sorted(df["訪問者"].unique().tolist())
    sel_visitor = st.sidebar.selectbox("担当者", visitor_list)

    ym_list = ["(全て)"] + sorted([x for x in df["_visit_ym"].unique().tolist() if x])
    sel_ym = st.sidebar.selectbox("年月(YYYY-MM)", ym_list)

    st.sidebar.subheader("企業フィルタ")

    customer_keyword = st.sidebar.text_input(
        "企業名(部分一部で検索)",
        placeholder="例:中央、工業"
    )
    if customer_keyword:
        matched_customers = [
            c for c in df["顧客名"].dropna().astype(str).unique().tolist()
            if customer_keyword in c
        ]
    else:
        matched_customers = []


    # 質問入力
    query = st.text_input("AIに質問する（例：最近のA社との商談内容は？）")

    if query:
        with st.spinner("AIが日報を読み込んでいます..."):
            # フィルタ作成
            #where = {"visitor": {"$eq": sel_visitor}} if sel_visitor != "(全て)" else None
            where = {}
            conds = []

            if sel_visitor != "(全て)":
                conds.append({"visitor" : {"$eq" : sel_visitor}})
            if sel_ym != "(全て)":
                conds.append({"visit_ym" :  {"$eq": sel_ym}})
            #企業フィルタ（キーワード入力あり、候補がある場合だけ）
            if customer_keyword and matched_customers:
                conds.append({"customer":{"$in": matched_customers}})
            if len(conds) == 0:
                where = None
            elif len(conds) == 1:
                where = conds[0]
            else:
                where = {"$and": conds}

            # 検索
            docs = vs.similarity_search(query, k=CFG.rag_k, filter=where)
            
            # 回答
            if docs:
                ans = answer_with_rag(llm, query, docs)
                st.subheader("🤖 AIの回答")
                st.write(ans)
                
                st.subheader("📋 根拠となった日報")
                for d in docs:
                    with st.expander(f"{d.metadata.get('visit_date')} - {d.metadata.get('customer')}"):
                        st.write(d.page_content)
            else:
                st.warning("該当するデータが見つかりませんでした。")

if __name__ == "__main__":
    main()