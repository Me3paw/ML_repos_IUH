import pandas as pd
import requests
import re
import os
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# Configuration
CSV_PATH = 'data.csv'
OLLAMA_URL = 'http://localhost:11434/api/chat'
MAX_WORKERS = 15     # Pushed to 15 for the 5090
SAVE_EVERY = 500

# Thread lock to prevent CSV corruption
save_lock = threading.Lock()

def check_gpu_status(model_name):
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
    if pd.isna(text) or str(text).strip() == "":
        return None

    # Short, direct English prompt fed directly to the user role
    prompt = f"""You are analyzing the sentiment of a Vietnamese Esports comment.
Rate it strictly from 1 to 5 based on this scale:
1 = Extremely Toxic, insulting, sarcastic, or mocking.
2 = Negative or disappointed.
3 = Neutral (e.g., just asking schedule/questions).
4 = Positive or praising.
5 = Extremely Positive, hyped, praising with intensifiers or emojis.

Comment to evaluate: "{text}"

Output ONLY a single digit (1, 2, 3, 4, or 5). Do not write any explanations or extra words."""

    payload = {
        "model": model_name,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": 1024,   # Reduced since the prompt is much shorter now
            "num_predict": 10, # Kept tiny to force it to shut up after outputting the number
            "top_k": 1
        }
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        response.raise_for_status()

        full_response = response.json().get('message', {}).get('content', '').strip()

        # Extract the first number between 1 and 5
        match = re.search(r'[1-5]', full_response)
        if match:
            return int(match.group())
        else:
            # Debug line kept intact for troubleshooting
            tqdm.write(f"\n[Debug] Model outputted: '{full_response}' for text: '{str(text)[:30]}...'")
            return None
            
    except Exception as e:
        tqdm.write(f"\n[Error] API Call Failed: {e}")
        return None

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

    col_a_idx = 1 # Update this if your text is in a different column
    col_name = df.columns[args.col]

    df[col_name] = df[col_name].astype(object)

    mask = df[col_name].isna() | (df[col_name].astype(str).str.strip() == "")
    indices_to_process = df[mask].index.tolist()

    if not indices_to_process:
        print(f"No rows left to process for column {args.col}.")
        return

    print(f"Processing {len(indices_to_process)} rows into column {args.col} using {args.model}...")

    completed_in_session = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_idx = {
            executor.submit(get_sentiment, df.iloc[idx, col_a_idx], args.model): idx
            for idx in indices_to_process
        }

        for future in tqdm(as_completed(future_to_idx), total=len(indices_to_process), desc="Labeling"):
            idx = future_to_idx[future]
            try:
                sentiment = future.result()

                with save_lock:
                    completed_in_session += 1

                    if sentiment is not None:
                        df.loc[idx, col_name] = sentiment

                    if completed_in_session % SAVE_EVERY == 0:
                        df.to_csv(CSV_PATH, index=False)
                        tqdm.write(f"\n[+] Auto-saved at {completed_in_session} rows.")

            except Exception as e:
                tqdm.write(f"\n[Error] Thread {idx} crashed: {e}")

    df.to_csv(CSV_PATH, index=False)
    print(f"\nDone! Column {args.col} updated with {args.model}")

if __name__ == "__main__":
    main()
