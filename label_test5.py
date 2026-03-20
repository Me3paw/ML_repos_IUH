import pandas as pd
import requests
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import os
import argparse

# Configuration
CSV_PATH = 'data.csv'
OLLAMA_URL = 'http://localhost:11434/api/chat' # Updated to chat endpoint
MAX_WORKERS = 10  # 5090 can handle more than 4
SAVE_EVERY = 500 # Don't throttle the disk

# Threading lock for safe CSV saving
save_lock = threading.Lock()

def check_gpu_status(model_name):
    """Checks GPU utilization and ensures the model is loaded."""
    print(f"=== Checking Status for {model_name} ===")
    try:
        response = requests.get('http://localhost:11434/api/ps', timeout=5)
        if response.status_code == 200:
            models = response.json().get('models', [])
            loaded = any(model_name.lower() in m['name'].lower() for m in models)
            if loaded:
                print(f"[+] Model {model_name} is confirmed loaded in VRAM.")
            else:
                print(f"[-] Warning: {model_name} not detected in /api/ps. Run it first.")
    except Exception as e:
        print(f"[-] Could not connect to Ollama API: {e}")

def get_sentiment(text, model_name):
    """Sends a chat prompt to Ollama and extracts the integer label from JSON."""
    if pd.isna(text) or str(text).strip() == "":
        return None

    system_prompt = """You are an expert Data Annotator for Vietnamese Esports (LoL, VCS).
Classify the sentiment of the following Vietnamese gamer comment on a scale of 1 to 5.

Scale:
1 = Very Negative (Toxic, severe insults, "ngu", "rác", or extreme SARCASM).
2 = Negative (Disappointment, mild criticism, "dở", sad emojis).
3 = Neutral (STRICTLY for pure facts or questions. Do not use if there is any opinion or emoji).
4 = Positive (Praise, encouragement, "hay", "cố lên").
5 = Very Positive (Extreme hype, "out trình", "đỉnh", "múa", strong positive emojis 🔥, ❤️).

CRITICAL RULES:
- SARCASM: If they praise but use mockery emojis (🤡, 🐧, 😂) or the context is a bad play -> Label 1.
- TOXIC PRAISE: Vietnamese gamers use curse words as intensifiers. "hay vcl", "múa tởm vl", "khét đm" are extreme praise -> Label 5 (Not Negative).
- NO NEUTRAL BIAS: If there is ANY adjective or emoji, force it to 1, 2, 4, or 5.

OUTPUT FORMAT:
You must output ONLY a valid JSON object in this exact format: {"nhan": <number>}"""

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Bình luận: {text}"}
        ],
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": 1024,
            "top_k": 1
        }
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        response.raise_for_status()
        
        # Extract content from chat response
        full_response = response.json().get('message', {}).get('content', '')
        
        # Try to parse JSON first
        try:
            data = json.loads(full_response)
            return int(data.get('nhan'))
        except:
            # Fallback to regex if JSON is slightly malformed
            match = re.search(r'[1-5]', str(full_response))
            return int(match.group()) if match else None
            
    except Exception as e:
        return None

def process_row(index, text, df, col_idx, model_name):
    """Worker function for threading."""
    sentiment = get_sentiment(text, model_name)
    if sentiment is not None:
        with save_lock:
            df.loc[index, df.columns[col_idx]] = sentiment
        return True
    return False

def main():
    parser = argparse.ArgumentParser(description='Label data using Ollama.')
    parser.add_argument('--model', type=str, required=True, help='Model name')
    parser.add_argument('--col', type=int, required=True, help='Column index to fill (0-indexed)')
    args = parser.parse_args()

    check_gpu_status(args.model)

    if not os.path.exists(CSV_PATH):
        print(f"Error: {CSV_PATH} not found.")
        return

    df = pd.read_csv(CSV_PATH)
    
    while len(df.columns) <= args.col:
        new_col_name = f"sentiment_label_{len(df.columns)}"
        df[new_col_name] = pd.NA
        print(f"Added column: {new_col_name}")

    col_a_idx = 1 
    target_col_idx = args.col
    col_name = df.columns[target_col_idx]
    df[col_name] = df[col_name].astype(object)

    mask = df[col_name].isna() | (df[col_name].astype(str).str.strip() == "")
    indices_to_process = df[mask].index.tolist()

    if not indices_to_process:
        print(f"No rows left to process for column {target_col_idx}.")
        return

    print(f"Processing {len(indices_to_process)} rows into column {target_col_idx} using {args.model}...")
    
    completed_in_session = 0
    # Use as_completed for better progress tracking
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(process_row, idx, df.iloc[idx, col_a_idx], df, target_col_idx, args.model): idx 
            for idx in indices_to_process
        }
        
        for future in tqdm(as_completed(futures), total=len(indices_to_process), desc="Labeling"):
            try:
                if future.result():
                    completed_in_session += 1
                    if completed_in_session % SAVE_EVERY == 0:
                        with save_lock:
                            df.to_csv(CSV_PATH, index=False)
            except Exception:
                pass

    df.to_csv(CSV_PATH, index=False)
    print(f"\nDone! Column {target_col_idx} updated with {args.model}")

if __name__ == "__main__":
    main()
