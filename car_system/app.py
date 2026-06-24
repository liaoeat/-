import cv2
import numpy as np
import streamlit as st
import os

# 1. 設定網頁的基本外觀與標題
st.set_page_config(page_title="YZU 智慧車閘監控系統", layout="wide")

st.title("🏫 元智大學智慧校園：機車通行證即時監控儀表板")
st.markdown("本系統整合後端 OpenCV 數位影像處理與前端監控網頁，即時審查校園車輛通行權限。")

# 2. 檢查並載入核心文字金鑰
template_path = 'yzu_logo.png'
if not os.path.exists(template_path):
    st.error(f"❌ 找不到模板圖片 '{template_path}'，請先準備好文字剪裁圖！")
    st.stop()

template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
w_t, h_t = template.shape[::-1]

# 3. 網頁版面配置：左邊顯示即時影像，右邊顯示通行狀態警報
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 閘門攝影機即時視訊串流")
    image_placeholder = st.empty()

with col2:
    st.subheader("🚨 核心安全審查狀態")
    status_placeholder = st.empty()
    match_placeholder = st.empty()

# 4. 啟動相機
camera_index = 0
cap = cv2.VideoCapture(camera_index)
# 網頁即時渲染迴圈
while cap.isOpened():
    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    try:
        # 💡 關鍵修正 1：水平翻轉畫面，確保「文字」不是鏡像反轉的！
        frame = cv2.flip(frame, 1)

        # 影像演算法處理 (HSV + 模板匹配)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # 藍色區間 (若環境太暗抓不到，可以把 V 值的 50 調低成 30)
        lower_blue = np.array([90, 50, 50])      
        upper_blue = np.array([130, 255, 255])  
        mask = cv2.inRange(hsv, lower_blue, upper_blue)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        system_status = "STANDBY"
        confidence = 0.0

        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1500: # 稍微調高面積門檻，過濾掉背景的小藍點雜訊
                x, y, w, h = cv2.boundingRect(contour)
                roi_gray = gray_frame[y:y+h, x:x+w]
                
                # 💡 關鍵修正 2：不管車子遠近，強制把抓到的藍色區塊「縮放」成跟模板一樣大
                roi_resized = cv2.resize(roi_gray, (w_t, h_t))
                
                # 進行比對
                res = cv2.matchTemplate(roi_resized, template, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                confidence = max_val
                
                # 💡 門檻值微調：縮放後可能會有些微失真，門檻可以稍微調寬鬆一點 (例如 0.35)
                if max_val > 0.35:
                    system_status = "PASSED"
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 4)
                    break # 找到有效車證就立刻跳出迴圈
                else:
                    system_status = "DENIED"
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)

        # 5. 將 OpenCV 的 BGR 格式轉為網頁通用的 RGB 格式
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

        # 6. 動態更新網頁右側面板
        if system_status == "PASSED":
            status_placeholder.markdown(
                "<h1 style='color: #2ecc71; text-align: center; background-color: #e8f8f5; padding: 20px; border-radius: 10px;'>🔓 ACCESS GRANTED<br><span style='font-size: 18px;'>元智大學車證認證通過</span></h1>", 
                unsafe_allow_html=True
            )
            match_placeholder.metric(label="金鑰匹配相似度", value=f"{confidence*100:.1f} %", delta="核可放行")
        elif system_status == "DENIED":
            status_placeholder.markdown(
                "<h1 style='color: #e74c3c; text-align: center; background-color: #fce4d6; padding: 20px; border-radius: 10px;'>🔒 ACCESS DENIED<br><span style='font-size: 18px;'>非本校通行證・禁止放行</span></h1>", 
                unsafe_allow_html=True
            )
            match_placeholder.metric(label="金鑰匹配相似度", value=f"{confidence*100:.1f} %", delta="- 標記為可疑目標", delta_color="inverse")
        else:
            status_placeholder.markdown(
                "<h1 style='color: #7f8c8d; text-align: center; background-color: #f4f6f7; padding: 20px; border-radius: 10px;'>📡 SCANNING...<br><span style='font-size: 18px;'>等待閘門車輛接近中</span></h1>", 
                unsafe_allow_html=True
            )
            match_placeholder.write("目前並未偵測到任何藍色通行目標。")

    except Exception as e:
        pass # 防止極端縮放導致系統崩潰

cap.release()
# 網頁即時渲染迴圈
while cap.isOpened():
    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    try:
        # 影像演算法處理 (HSV + 模板匹配)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        lower_blue = np.array([90, 50, 50])      
        upper_blue = np.array([130, 255, 255])  
        mask = cv2.inRange(hsv, lower_blue, upper_blue)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        system_status = "STANDBY"
        confidence = 0.0

        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1000:
                x, y, w, h = cv2.boundingRect(contour)
                roi_gray = gray_frame[y:y+h, x:x+w]
                
                if roi_gray.shape[0] >= h_t and roi_gray.shape[1] >= w_t:
                    res = cv2.matchTemplate(roi_gray, template, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    confidence = max_val
                    
                    if max_val > 0.45:
                        system_status = "PASSED"
                        logo_x = x + max_loc[0]
                        logo_y = y + max_loc[1]
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 4)
                        cv2.rectangle(frame, (logo_x, logo_y), (logo_x + w_t, logo_y + h_t), (0, 255, 255), 2)
                        break # 找到就直接判定成功
                    else:
                        system_status = "DENIED"
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)

        # 5. 將 OpenCV 的 BGR 格式轉為網頁通用的 RGB 格式
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

        # 6. 動態更新網頁右側面板
        if system_status == "PASSED":
            status_placeholder.markdown(
                "<h1 style='color: #2ecc71; text-align: center; background-color: #e8f8f5; padding: 20px; border-radius: 10px;'>🔓 ACCESS GRANTED<br><span style='font-size: 18px;'>元智大學車證認證通過</span></h1>", 
                unsafe_allow_html=True
            )
            match_placeholder.metric(label="金鑰匹配相似度", value=f"{confidence*100:.1f} %", delta="核可放行")
        elif system_status == "DENIED":
            status_placeholder.markdown(
                "<h1 style='color: #e74c3c; text-align: center; background-color: #fce4d6; padding: 20px; border-radius: 10px;'>🔒 ACCESS DENIED<br><span style='font-size: 18px;'>非本校通行證・禁止放行</span></h1>", 
                unsafe_allow_html=True
            )
            match_placeholder.metric(label="金鑰匹配相似度", value=f"{confidence*100:.1f} %", delta="- 標記為可疑目標", delta_color="inverse")
        else:
            status_placeholder.markdown(
                "<h1 style='color: #7f8c8d; text-align: center; background-color: #f4f6f7; padding: 20px; border-radius: 10px;'>📡 SCANNING...<br><span style='font-size: 18px;'>等待閘門車輛接近中</span></h1>", 
                unsafe_allow_html=True
            )
            match_placeholder.write("目前並未偵測到任何藍色通行目標。")

    except Exception as e:
        pass # 遇到極端畫面直接忽略，防止系統崩潰

cap.release()