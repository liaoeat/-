# 元智大學智慧校園：機車通行貼紙自動偵測系統
This project is an automated motorcycle pass sticker detection application tailored for the YZU campus environment.

本專案為元智大學電機工程學系乙組「電腦視覺與影像處理概論」期末專題。
旨在利用數位影像處理技術，針對元智大學校園內機車之通行貼紙進行即時色彩與幾何特徵偵測，達成輕量化、高效率的智慧校園車輛管理。

## 🎯 專題目標
* **痛點解決**：傳統校園機車通行權限需依賴管理人員肉眼辨識，效率較低。
* **核心技術**：基於 OpenCV 影像庫，採用 **HSV 色域空間過濾 (Color Filtering)** 與 **輪廓幾何特徵篩選 (Contour Features Detection)**，不需耗費龐大運算資源訓練深度學習模型，即可在低功耗設備（如筆電、USB鏡頭）上實現高影格率（High FPS）的動態物件偵測。

## 🛠️ 系統架構與偵測邏輯
1. **影像輸入**：透過 OpenCV 即時讀取 WebCam 視訊串流。
2. **色彩空間轉換**：將預設的 BGR 影像轉換為對光照干擾更具魯棒性（Robust）的 HSV 色彩空間。
3. **色彩二值化遮罩**：設定標準元智車證藍色範圍，生成特徵遮罩（Mask）。
4. **形態學與幾何篩選**：透過 `findContours` 提取邊界，並設定面積閾值（Area Threshold > 500）剔除背景中的微小藍色雜訊。
5. **即時繪製標籤**：計算 Bounding Box 座標，並在畫面上動態標註 `[YZU Motor Sticker]` 綠色追蹤框。
元智大學智慧校園：機車通行貼紙自動偵測系統 (終極防偽版)

This project is an advanced automated motorcycle pass sticker detection application tailored for the YZU campus environment, featuring anti-counterfeit edge detection and auto-recovery mechanisms.

本專案為元智大學電機工程學系乙組「電腦視覺與影像處理概論」期末專題。
旨在利用進階數位影像處理技術，針對元智大學校園內機車之通行貼紙進行即時色彩、幾何特徵與字體骨架偵測，達成高準確度、抗偽造的智慧校園車輛管理。

🎯 專題目標與痛點解決

痛點解決：傳統校園機車通行權限需依賴管理人員肉眼辨識，效率較低，且傳統影像二值化容易受到相似排版（偽陽性 False Positive）的欺騙。

核心技術升級：本系統棄用容易受干擾的全圖亮度比對，改採 Canny 邊緣骨架特徵提取 (Edge Skeleton Extraction)，搭配 動態影像標準化 (Image Standardization) 與 智慧防呆機制。不需耗費龐大運算資源訓練深度學習模型，即可在低功耗設備上實現極高防偽能力的動態物件偵測。

🛠️ 核心系統架構與防偽邏輯

本系統具備嚴格的「多階段過濾防線」，確保辨識的絕對精準：

色彩與幾何初篩 (Color & Shape Filtering)：

轉換至 HSV 色彩空間鎖定特定藍色。

計算目標的「圓形度 (Circularity)」與「長寬比 (Aspect Ratio)」，強制過濾掉非車證形狀的藍色雜訊（如衣物、長方形物體）。

距離錨定與標準化 (Distance Constraint & Normalization)：

限制觸發辨識的物理距離（像素寬度限制），確保車證位於最佳解析度範圍。

將鎖定的目標強制轉換為 300x300 像素的標準正方形，消除物理距離帶來的微小縮放誤差。

精準區域裁切 (ROI Cropping)：

僅擷取標準化影像的上半部（文字主體區），徹底排除下方流水號、機車圖案等非必要特徵的干擾。

Canny 邊緣骨架比對 (Edge Feature Matching)：

終極防偽核心：透過高斯模糊去噪後，使用 Canny 演算法萃取文字的「筆畫骨架」。

僅有筆畫走向完全吻合的「元智大學」能通過超嚴格的相似度門檻，完美封殺排版相似但字體不同的假車證（如：飛盟大學）。

智慧翻轉防呆機制 (Auto-Rotation Recovery)：

考量實際張貼或使用者手持可能上下顛倒，系統若偵測到極低的分數，會在背景自動將影像旋轉 180 度進行二次驗證。正拿、反拿皆能瞬間解鎖。

🚀 環境安裝與執行步驟

1. 安裝環境相依套件

本系統開發基於 Python 3.x 環境，執行前請確保已透過終端機安裝 OpenCV 與 NumPy 庫：

pip install opencv-python numpy


2. 系統啟動

確保專案資料夾內包含主程式 main.py 與基準金鑰模板 yzu_logo.png。
在終端機輸入以下指令啟動多執行緒系統（後端視覺運算 + 前端網頁儀表板）：

python main.py


3. 操作說明

程式啟動後將自動開啟瀏覽器前往 http://localhost:8080 查看即時監控儀表板。

請將車證對準攝影機，並保持適當的「固定距離」（讓車證佔據畫面適當比例）。

辨識成功時，儀表板將顯示綠色「ACCESS GRANTED」；若為無效或偽造車證，將嚴格阻擋並顯示紅色「DENIED」。

在本機攝影機視窗按下 q 鍵即可安全關閉系統。
## 🚀 環境安裝與執行步驟

### 1. 安裝環境相依套件
本系統開發基於 Python 3.x 環境，執行前請確保已透過終端機安裝 OpenCV 與 NumPy 庫：
```bash
pip install opencv-python numpy