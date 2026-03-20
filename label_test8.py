import pandas as pd
import requests
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import subprocess
import os
import argparse

# Configuration
CSV_PATH = 'data.csv'
OLLAMA_URL = 'http://localhost:11434/api/generate'
MAX_WORKERS = 15
SAVE_EVERY = 500

# Threading lock for safe CSV saving
save_lock = threading.Lock()

def check_gpu_status(model_name):
    """Checks GPU utilization and ensures the model is loaded."""
    print(f"=== Checking Status for {model_name} ===")
    try:
        response = requests.get('http://localhost:11434/api/ps', timeout=5)
        if response.status_code == 200:
            models = response.json().get('models', [])
            # Match model name (case-insensitive and prefix match)
            loaded = any(model_name.lower() in m['name'].lower() for m in models)
            if loaded:
                print(f"[+] Model {model_name} is confirmed loaded in VRAM.")
            else:
                print(f"[-] Warning: {model_name} not detected in /api/ps. Run it first.")
    except Exception as e:
        print(f"[-] Could not connect to Ollama API: {e}")

def get_sentiment(text, model_name):
    """Sends a stateless prompt to Ollama and extracts the integer label."""
    if pd.isna(text) or str(text).strip() == "":
        return None

    prompt = f"""Bạn là một chuyên gia gán nhãn dữ liệu (Data Annotator) cực kỳ gai góc, am hiểu sâu sắc và thực tế về văn hóa Esports Việt Nam (LMHT, VCS, Liên Quân). Bạn có khả năng đọc vị cực tốt giữa lời khen thật lòng, lời chửi bới độc hại và sự mỉa mai (cà khịa/sarcasm) thâm độc của game thủ từ những dòng bình luận thô (chưa qua chỉnh sửa, chứa đầy teencode và emoji).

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

Yêu cầu: AI phải tự tư duy ngầm (internal reasoning) trước khi đưa ra kết quả. TUY NHIÊN, ở kết quả hiển thị, CHỈ TRẢ VỀ DUY NHẤT 1 CON SỐ (1, 2, 3, 4, hoặc 5). Không giải thích, không thêm ký tự đặc biệt, không có dấu chấm.

Bình luận: {text}
Nhãn:"""

    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0}
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=45)
        response.raise_for_status()
        full_response = response.json().get('response', '')
        match = re.search(r'[1-5]', str(full_response))
        if match:
            return int(match.group())
        else:
            tqdm.write(f"\n[Debug] Model outputted: '{full_response}' for text: '{str(text)[:30]}...'")
            return None

    except Exception as e:
        tqdm.write(f"\n[Error] API Call Failed: {e}")
        return None

def process_row(index, text, df, col_idx, model_name):
    """Worker function for threading."""
    sentiment = get_sentiment(text, model_name)
    if sentiment is not None:
        with save_lock:
            df.iloc[index, col_idx] = sentiment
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
    
    # Ensure column exists
    while len(df.columns) <= args.col:
        new_col_name = f"sentiment_label_{len(df.columns)}"
        df[new_col_name] = pd.NA
        print(f"Added column: {new_col_name}")

    col_a_idx = 1 # cleaned_step_3
    target_col_idx = args.col

    # Ensure target column is object type
    col_name = df.columns[target_col_idx]
    df[col_name] = df[col_name].astype(object)

    # Main Processing
    mask = df[col_name].isna() | (df[col_name].astype(str).str.strip() == "")
    indices_to_process = df[mask].index.tolist()

    if not indices_to_process:
        print(f"No rows left to process for column {target_col_idx}.")
        return

    print(f"Processing {len(indices_to_process)} rows into column {target_col_idx} using {args.model}...")
    
    completed_in_session = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(process_row, idx, df.iloc[idx, col_a_idx], df, target_col_idx, args.model): idx 
            for idx in indices_to_process
        }
        
        for future in tqdm(futures, total=len(indices_to_process), desc="Labeling"):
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
