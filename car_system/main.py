import cv2
import numpy as np
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
import time

# ==========================================
# 1. 核心影像辨識邏輯 (後端)
# ==========================================
template_path = 'yzu_logo.png'
if not os.path.exists(template_path):
    print(f"❌ 錯誤：找不到 '{template_path}'，請確認文字剪裁圖在同個資料夾！")
    exit()

# 讀取「元智大學」文字模板並轉為灰階
template_raw = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
h_t, w_t = template_raw.shape[:2] # 取得模板的高與寬

# 全域變數：用來把辨識結果傳遞給網頁伺服器
latest_status = "📡 SCANNING... 等待車輛接近"
latest_color = "#7f8c8d"
data_lock = threading.Lock()

def run_vision_system():
    global latest_status, latest_color
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ 錯誤：無法開啟攝影機，請檢查硬體或權限！")
        return

    print("=" * 60)
    print("【後端影像辨識系統】固定距離 + 骨架防偽版 已啟動...")
    print("提示：請將車證放置於鏡頭前固定距離，讓車證大小適中。")
    print("=" * 60)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
            
        frame = cv2.flip(frame, 1) # 水平翻轉
        
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # 【第一關】：過濾藍色區域
        lower_blue = np.array([90, 50, 50])      
        upper_blue = np.array([130, 255, 255])  
        mask = cv2.inRange(hsv, lower_blue, upper_blue)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        found_blue_object = False
        found_valid_pass = False
        temp_status = "📡 SCANNING... 請將車證對準鏡頭並保持固定距離"
        temp_color = "#7f8c8d"
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 2000: # 稍微提高面積要求，避免遠處雜訊
                continue

            # 【第二關】：形狀與「固定距離」大小分析
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0: continue
            
            circularity = 4 * np.pi * (area / (perimeter * perimeter))
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = float(w) / h
            
            # 距離限制：車證的寬度 w 應該在 120 到 400 像素之間
            if 0.7 <= aspect_ratio <= 1.3 and circularity > 0.6:
                if w < 120 or w > 400:
                    continue # 太遠或太近，直接不理它！
                    
                found_blue_object = True
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 165, 0), 2)
                cv2.putText(frame, "Target Locked", (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 1)

                # 【第三關】：標準化大小 + 邊緣骨架比對 (終極防偽)
                roi_gray = gray_frame[y:y+h, x:x+w]
                
                # 1. 強制將抓到的圓形變成 300x300 的標準正方形
                roi_standard = cv2.resize(roi_gray, (300, 300))
                
                # 2. 精準裁切上半部文字區 (縮小範圍，排除邊緣雜訊)
                roi_text_area = roi_standard[20:140, 30:270] 
                
                # 3. 邊緣偵測 (Canny Edge Detection) - 萃取文字的「筆畫骨架」
                blurred_roi = cv2.GaussianBlur(roi_text_area, (3, 3), 0)
                roi_edges = cv2.Canny(blurred_roi, 50, 150)
                
                # 4. 準備標準尺寸的模板骨架
                target_w = 190 # 設定文字標準寬度
                target_h = int(target_w * (h_t / w_t))
                standard_template = cv2.resize(template_raw, (target_w, target_h))
                template_edges = cv2.Canny(standard_template, 50, 150)
                
                # 5. 進行正向骨架比對
                res = cv2.matchTemplate(roi_edges, template_edges, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(res)
                
                # 💡 [防呆升級] 自動翻轉辨識：如果正向的分數太低，把圓形轉 180 度再測一次！
                if max_val <= 0.12:
                    roi_standard_rotated = cv2.rotate(roi_standard, cv2.ROTATE_180)
                    roi_text_area_rotated = roi_standard_rotated[20:140, 30:270]
                    blurred_roi_rot = cv2.GaussianBlur(roi_text_area_rotated, (3, 3), 0)
                    roi_edges_rot = cv2.Canny(blurred_roi_rot, 50, 150)
                    
                    res_rot = cv2.matchTemplate(roi_edges_rot, template_edges, cv2.TM_CCOEFF_NORMED)
                    _, max_val_rot, _, _ = cv2.minMaxLoc(res_rot)
                    
                    # 如果翻轉 180 度後的分數比較高，就採用翻轉後的分數
                    if max_val_rot > max_val:
                        max_val = max_val_rot

                # 絕對防線：真車證的分數通常在 0.15 ~ 0.35，假車證在 0.03 ~ 0.09。門檻設為 0.12。
                if max_val > 0.12:
                    # 分數放大轉換成百分比 (最高 99%)
                    display_score = min(max_val * 350, 99.9)
                    temp_status = f"🔓 ACCESS GRANTED (元智車證通過 - 骨架吻合: {display_score:.1f}%)"
                    temp_color = "#2ecc71" 
                    
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 4)
                    cv2.putText(frame, f"YZU VERIFIED: {display_score:.1f}%", (max(0, x), max(10, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    found_valid_pass = True
                    break
                else:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    display_score = max_val * 100 # 失敗時顯示真實的超低分數
                    cv2.putText(frame, f"DENIED: {display_score:.1f}%", (max(0, x), max(10, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # 狀態更新邏輯
        if found_blue_object and not found_valid_pass:
            temp_status = "🚫 禁止通過 (非本校車證)"
            temp_color = "#e74c3c"

        with data_lock:
            latest_status = temp_status
            latest_color = temp_color
            
        cv2.imshow('YZU WebCam Scanner (Press q to quit)', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

# ==========================================
# 2. 簡易網頁儀表板伺服器 (前端)
# ==========================================
class SimpleWebDashboard(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "text/html; charset=utf-8")
        self.end_headers()
        
        with data_lock:
            current_status = latest_status
            current_color = latest_color
        
        html = f"""
        <!DOCTYPE html>
        <html lang="zh-TW">
        <head>
            <meta charset="UTF-8">
            <meta http-equiv="refresh" content="1"> 
            <title>元智車閘監控系統</title>
            <style>
                body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; text-align: center; background-color: #f4f6f7; padding-top: 50px; margin: 0; }}
                .container {{ max-width: 650px; margin: 0 auto; background: white; padding: 40px; border-radius: 15px; box-shadow: 0px 4px 15px rgba(0,0,0,0.08); }}
                .status-box {{ color: white; background-color: {current_color}; padding: 30px; border-radius: 10px; font-size: 22px; font-weight: bold; margin-top: 25px; transition: background-color 0.3s ease; }}
                h2 {{ color: #2c3e50; margin-bottom: 5px; }}
                p {{ color: #7f8c8d; margin-top: 0; }}
                .footer {{ margin-top: 30px; font-size: 12px; color: #bdc3c7; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h2>🏫 元智大學智慧車閘</h2>
                <p>警衛室即時遠端監控儀表板</p>
                <div class="status-box">{current_status}</div>
                <div class="footer">系統更新時間: {time.strftime('%Y-%m-%d %H:%M:%S')}</div>
            </div>
        </body>
        </html>
        """
        self.wfile.write(html.encode("utf-8"))
        
    def log_message(self, format, *args): 
        return

def start_web_server():
    try:
        server = HTTPServer(('localhost', 8080), SimpleWebDashboard)
        server.serve_forever()
    except Exception as e:
        print(f"網頁伺服器異常: {e}")

# ==========================================
# 3. 系統主程式啟動區
# ==========================================
if __name__ == '__main__':
    web_thread = threading.Thread(target=start_web_server, daemon=True)
    web_thread.start()
    time.sleep(0.5)
    webbrowser.open('http://localhost:8080')
    run_vision_system()