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
OLLAMA_URL = 'http://localhost:11434/api/chat'  # FIXED: Directing specifically to chat endpoint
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

    system_prompt = """Bạn là một chuyên gia gán nhãn dữ liệu (Data Annotator) cực kỳ gai góc, am hiểu sâu sắc và thực tế về văn hóa Esports Việt Nam (LMHT, VCS, Liên Quân). Bạn có khả năng đọc vị cực tốt giữa lời khen thật lòng, lời chửi bới độc hại và sự mỉa mai (cà khịa/sarcasm) thâm độc của game thủ từ những dòng bình luận thô (chưa qua chỉnh sửa, chứa đầy teencode và emoji).

Nhiệm vụ: Phân loại cảm xúc của bình luận Esports sau đây theo thang điểm từ 1 đến 5.

Thang đo cảm xúc:
1 = Rất tiêu cực (Toxic, chửi bới nặng nề, xúc phạm thạm tệ: "ngu", "mù mắt", "cút", "rác", "báo thủ", "choke", hoặc mỉa mai cực độ).
2 = Tiêu cực (Thất vọng, chê trách nhẹ, "dở quá", "haizz", "xuống phong độ", buồn bã về kết quả).
3 = Trung lập (CHỈ DÀNH CHO: Hỏi đáp thông tin thuần túy, hỏi lịch thi đấu, hoặc bình luận tường thuật trận đấu không kèm bất kỳ tính từ khen/chê hay emoji biểu cảm nào).
4 = Tích cực (Khen ngợi, cổ vũ, "hay", "cố lên", "quá ổn", "gánh team").
5 = Rất tích cực (Phấn khích tột độ, "out trình", "đỉnh", "cháy", "múa", "khét", kèm biểu cảm mạnh, emoji tích cực).

QUY TẮC GÁN NHÃN NGHIÊM NGẶT (BẮT BUỘC TUÂN THỦ):

CẤM LẠM DỤNG NHÃN 3: Trong Esports, game thủ rất ít khi trung lập. Nếu bình luận CÓ BẤT KỲ tính từ đánh giá nào (hay, dở, ghê, tệ...) hoặc từ lóng, emoji biểu cảm, TUYỆT ĐỐI KHÔNG được gán nhãn 3. Hãy mạnh dạn ép nó về 1, 2 hoặc 4, 5.

NHẬN BIẾT MỈA MAI (SARCASM/CÀ KHỊA): Nếu khen nhưng phi logic với ngữ cảnh tồi tệ (ví dụ: "đánh hay quá lần sau đừng đánh nữa", "MVP đội bạn", "ngài đánh kinh quá 🐧") -> BẮT BUỘC gán nhãn 1.

CHỬI THỀ ĐỂ TÔN VINH (INTENSIFIER): Các từ "vcl", "vl", "đm", "vãi", "tởm", "đéo" đi kèm lời khen (ví dụ: "hay vcl", "khét đm", "múa tởm vl") là cảm xúc RẤT TÍCH CỰC -> BẮT BUỘC gán nhãn 5. Không được nhầm lẫn thành tiêu cực.

XỬ LÝ EMOJI GỐC, TEENCODE VÀ SLANG:
"check map", "=)))", ":))", "haha", "🐧", "🤡" (sau một pha xử lý lỗi) -> Mỉa mai (1).
"haizz", "huhu", "T_T", ":(", "😭", "😢", "-_-" -> Tiêu cực (2).
"👍","ghê", "wow", "cũng được" -> tích cực (4)
"🔥", "❤️", "💯", "🐐", "<3", "đỉnhhh" (sau pha highlight) -> Rất tích cực (5).

MỈA MAI BẰNG EMOJI (MOCKERY/TOXIC EMOJI): Các emoji mang tính cười cợt (😂, 🤣, 🤡, 🐧) khi đi kèm với từ ngữ công kích, hạ bệ fan/tuyển thủ (ví dụ: "sủa", "con", "cút", "khóc", "cay", "rác") mang ý nghĩa châm biếm, toxic tột độ -> BẮT BUỘC gán nhãn 1. Tuyệt đối không được hiểu nhầm các emoji này là sự phấn khích tích cực (5).

Yêu cầu: BẮT BUỘC trả về dữ liệu dưới dạng JSON với định dạng chính xác sau: {"nhan": <số từ 1 đến 5>}"""

    payload = {
        "model": model_name,
        "format": "json",   # <--- THE MAGIC BULLET. Forces valid JSON output.
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Bình luận: {text}"} # Removed the "Nhãn:" trap
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": 1024,
            "top_k": 1
            # Removed num_predict entirely so it has room to type the JSON brackets
        }
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        response.raise_for_status()

        full_response = response.json().get('message', {}).get('content', '')
        
        # Parse the JSON directly
        import json
        try:
            data = json.loads(full_response)
            sentiment_value = int(data.get('nhan'))
            
            # Sanity check to ensure it's 1-5
            if 1 <= sentiment_value <= 5:
                return sentiment_value
            else:
                return None
        except json.JSONDecodeError:
            # Fallback regex just in case it messes up the JSON slightly
            match = re.search(r'[1-5]', str(full_response))
            if match:
                return int(match.group())
            else:
                tqdm.write(f"\n[Debug] JSON Parsing failed. Raw output: '{full_response}'")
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

                # FIXED: Added save lock for thread safety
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
