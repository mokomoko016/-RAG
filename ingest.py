# ingest.py
# -*- coding: utf-8 -*-
import os
import json
import time
import hashlib
import gc
from typing import Any, Dict, Iterator, List, Tuple, Optional

import pandas as pd
import chromadb
from chromadb.config import Settings

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# ========= 設定 =========
EXCEL_PATH = "daily_reports.xlsx"
SHEET_NAME = "Sec2 訪問記録 (5)"
PERSIST_DIR = "./chroma_db"
COLLECTION = "sales_reports"

EMBED_MODEL = "nomic-embed-text"

# まずは軽め推奨（安定したら上げる）
BATCH_SIZE = 8          # 32〜64推奨
MAX_CHARS_PER_CHUNK = 800  # 1200〜1800くらいが止まりにくい
OVERLAP = 100            # 文脈維持（少し重くなる）

CHECKPOINT_PATH = "./ingest_checkpoint.json"
SLEEP_SEC_PER_BATCH = 0.0  # Ollamaが詰まる場合 0.2 など入れると安定することがある
# =======================


def sha1_text(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()

def safe_str(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()

def to_iso_date(x: Any) -> str:
    dt = pd.to_datetime(x, errors="coerce")
    if pd.isna(dt):
        return ""
    return dt.strftime("%Y-%m-%d")

def to_ym(iso_date: str) -> str:
    return iso_date[:7] if iso_date else ""

def amount_bucket(v: Any) -> str:
    try:
        n = float(v)
    except Exception:
        return "unknown"
    if n <= 0: return "0"
    if n < 1_000_000: return "1-99万"
    if n < 5_000_000: return "100-499万"
    return "500万+"

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    # 列番号ベース救済
    idx_map = {0:"訪問者",1:"顧客名",2:"部署名",3:"面談者",4:"訪問日",6:"商談金額",7:"内容",8:"分類",9:"訪問目的"}
    cols = list(df.columns)
    for idx, name in idx_map.items():
        if idx < len(cols) and name not in df.columns:
            df = df.rename(columns={cols[idx]: name})

    for name in ["訪問者","顧客名","部署名","面談者","訪問日","商談金額","内容","分類","訪問目的"]:
        if name not in df.columns:
            df[name] = ""
    return df

def chunk_text(text: str, max_chars: int, overlap: int) -> List[str]:
    # できるだけ改行単位で切る（乱暴な文字カットより止まりにくく精度も出る）
    if len(text) <= max_chars:
        return [text]
    parts = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        # 改行が近くにあればそこまで伸ばす/縮める
        window = text[start:end]
        cut = window.rfind("\n")
        if cut > max_chars * 0.6:
            end = start + cut
        parts.append(text[start:end])
        start = max(0, end - overlap)
        if start >= len(text):
            break
    # 空chunk除去
    return [p.strip() for p in parts if p.strip()]

def row_to_docs(row: pd.Series, row_id: int) -> List[Tuple[str, Document]]:
    visitor = safe_str(row["訪問者"])
    customer = safe_str(row["顧客名"])
    dept = safe_str(row["部署名"])
    person = safe_str(row["面談者"])
    visit_iso = to_iso_date(row["訪問日"])
    visit_ym = to_ym(visit_iso)
    category = safe_str(row["分類"])
    purpose = safe_str(row["訪問目的"])
    content = safe_str(row["内容"])

    header = (
        f"訪問者:{visitor}\n"
        f"顧客名:{customer}\n"
        f"部署名:{dept}\n"
        f"面談者:{person}\n"
        f"訪問日:{visit_iso}\n"
        f"分類:{category}\n"
        f"訪問目的:{purpose}\n"
    )
    full = header + "\n内容:\n" + content

    chunks = chunk_text(full, MAX_CHARS_PER_CHUNK, OVERLAP)
    out: List[Tuple[str, Document]] = []

    base_key = f"{row_id}|{visit_iso}|{visitor}|{customer}|{sha1_text(content)[:12]}"
    base_id = sha1_text(base_key)

    for ci, ch in enumerate(chunks):
        doc_id = sha1_text(f"{base_id}|chunk:{ci}")
        meta = {
            "doc_id": doc_id,
            "row_id": int(row_id),
            "chunk_id": int(ci),
            "doc_type": "report_chunk",
            "visitor": visitor,
            "customer": customer,
            "dept": dept,
            "person": person,
            "visit_date": visit_iso,
            "visit_ym": visit_ym,
            "category": category,
            "purpose": purpose,
            "amount_bucket": amount_bucket(row.get("商談金額", "")),
        }
        out.append((doc_id, Document(page_content=ch, metadata=meta)))
    return out

def load_checkpoint() -> Dict[str, int]:
    if not os.path.exists(CHECKPOINT_PATH):
        return {"next_row": 0}
    try:
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"next_row": 0}

def save_checkpoint(next_row: int) -> None:
    with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
        json.dump({"next_row": next_row}, f, ensure_ascii=False, indent=2)

def get_vectorstore() -> Chroma:
    os.makedirs(PERSIST_DIR, exist_ok=True)
    client = chromadb.PersistentClient(
        path=PERSIST_DIR,
        settings=Settings(anonymized_telemetry=False),
    )
    emb = OllamaEmbeddings(model=EMBED_MODEL)
    return Chroma(
        client=client,
        collection_name=COLLECTION,
        embedding_function=emb,
    )

def main():
    print("Loading Excel...")
    df = pd.read_excel(EXCEL_PATH, sheet_name=SHEET_NAME)
    df = normalize_columns(df)
    print(f"Rows: {len(df):,}")

    # vs = get_vectorstore()  <-- ループ内で作り直すので、ここでは不要です

    cp = load_checkpoint()
    start_row = cp.get("next_row", 0)
    t0 = time.time()
    
    # 100行ごとにDB接続をリセットするためのループ
    chunk_size = 100 
    for base_rid in range(start_row, len(df), chunk_size):
        # --- ここでDB接続を新しく開く（メモリリフレッシュのため） ---
        vs = Chroma(
            client=chromadb.PersistentClient(path=PERSIST_DIR),
            collection_name=COLLECTION,
            embedding_function=OllamaEmbeddings(model=EMBED_MODEL),
        )

        end_rid = min(base_rid + chunk_size, len(df))
        for rid in range(base_rid, end_rid):
            try:
                row = df.iloc[rid]
                pairs = row_to_docs(row, rid)
                if not pairs: continue

                ids, docs = zip(*pairs)
                vs.add_documents(list(docs), ids=list(ids))
                
                # 1行ごとにチェックポイントを保存
                save_checkpoint(rid + 1)
                
                if rid % 10 == 0:
                    elapsed = (time.time() - t0) / 60
                    print(f"✅ Row {rid:,}/{len(df)-1:,} 完了 (開始から {elapsed:.1f} 分)")

            except Exception as e:
                print(f"❌ Row {rid} でエラー: {e}")
                continue
        
        # --- 100行ごとに変数を削除してメモリを掃除する ---
        del vs
        gc.collect() 
        print(f"--- {end_rid}行到達: メモリを掃除して次へ進みます ---")
        time.sleep(1) # 少し待機してPCを落ち着かせる

    print("Done.")
    print("Checkpoint file:", CHECKPOINT_PATH)

if __name__ == "__main__":
    main()


