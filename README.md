# README: Quy trình xây dựng ứng dụng Machine Learning

## 1. Nguồn dữ liệu và lý do chọn
- Dữ liệu được sinh/gom từ notebook **1_Data_Generation.ipynb** và lưu thành các file CSV.
- Sinh dữ liệu mô phỏng dựa trên phân phối hợp lý cho các biến nhân khẩu học và hành vi.
- Kết hợp các thông tin rời rạc thành một bộ dữ liệu có tính logic (ví dụ: recency, frequency, monetary phải đồng nhất).
- Tập dữ liệu bao gồm cả biến **số (numeric)** và **phân loại (categorical)**, phù hợp cho việc huấn luyện các mô hình phân loại nhị phân.
- Bộ dữ liệu khách hàng do doanh nghiệp thu thập trong quá trình bán hàng, bao gồm thông tin giao dịch (recency, frequency, monetary), nhân khẩu học (tuổi, giới tính, nghề nghiệp, thu nhập) và hành vi tiêu dùng (loại sản phẩm mua, nhóm RFM).
- Lý do chọn:
  - Có đủ đặc trưng đa dạng (cả định lượng và định tính).
  - Dữ liệu mô phỏng tình huống thực tế, có thể áp dụng trong kinh doanh để dự đoán hành vi khách hàng hoặc phân loại đối tượng.
  - Bộ dữ liệu này phản ánh hành vi và đặc điểm của khách hàng, rất phù hợp để phân tích, dự đoán khả năng mua lại hoặc rời bỏ, từ đó hỗ trợ các chiến lược marketing và chăm sóc khách hàng.

## 2. Quy trình xử lý dữ liệu và tạo đặc trưng
- Thực hiện trong notebook **2_Exploratory_Data_Analysis.ipynb**:
  - Kiểm tra dữ liệu thiếu, ngoại lai, phân phối biến, tương quan giữa các biến.
  - Phân tích thống kê mô tả để hiểu phân phối dữ liệu.
  - Tạo thêm đặc trưng từ RFM (Recency-Frequency-Monetary), phân nhóm khách hàng thành các segment (Champions, Loyal, At Risk, Hibernating).
  - Trực quan hóa mối quan hệ giữa các biến, ví dụ giữa thu nhập và chi tiêu, hoặc giữa recency và khả năng mua lại.
  - Phân loại cột thành:
    - `numeric_columns`: các biến định lượng.
    - `categorical_columns`: các biến định tính.
  - Tiền xử lý:
    - Chuẩn hóa (scaling) cho biến số.
    - One-hot encoding cho biến phân loại.
  - Tạo pipeline `ColumnTransformer` để đảm bảo quy trình xử lý thống nhất cho train/test và ứng dụng.

## 3. Phương pháp xây dựng và đánh giá mô hình
- Notebook **3_1_Models_Compare.ipynb** và **3_2_Model_Building.ipynb**:
  - So sánh nhiều mô hình khác nhau: Logistic Regression, Random Forest, XGBoost.
  - Áp dụng **GridSearchCV** và **RandomizedSearchCV** để tuning hyperparameters.
  - Đánh giá mô hình theo nhiều chỉ số:
    - **Accuracy, Precision, Recall, F1-score**.
    - **ROC-AUC** để đo khả năng phân biệt lớp.
    - **Confusion Matrix** để phân tích False Positive / False Negative.
    - **Precision-Recall Curve** để đánh giá trade-off giữa Precision và Recall.
    - So sánh hiệu quả giữa các mô hình.
    - **Mô hình chính**: XGBoost Classifier, vì cho kết quả tốt nhất về ROC-AUC và khả năng xử lý dữ liệu không tuyến tính.
    - **Pipeline**: Kết hợp tiền xử lý (scaler + encoder) và huấn luyện mô hình.
    - **Đánh giá**:
      - ROC-AUC được chọn làm thước đo chính vì cân bằng precision và recall.
      - Kết hợp thêm confusion matrix để kiểm tra false positives và false negatives.
    - Lưu model và preprocessor đã huấn luyện để triển khai.
- Notebook **4_Model_Evaluation.ipynb**:
  - Phân tích chi tiết mô hình tốt nhất.
  - Sử dụng **SHAP** để giải thích đóng góp của từng feature.

## 4. Insights rút ra từ mô hình
- Một số đặc trưng có ảnh hưởng lớn đến dự đoán (theo SHAP và feature importance).
- Có sự cân bằng giữa việc tối ưu Precision và Recall tùy mục tiêu kinh doanh:
  - Nếu muốn **giảm thiểu rủi ro bỏ sót (False Negatives)** → ưu tiên Recall.
  - Nếu muốn **giảm thiểu cảnh báo sai (False Positives)** → ưu tiên Precision.
- **Discount Percentage (giảm giá)**: Mức giảm giá cao thì khả năng mua lại cao.
- **Income (Thu nhập)**: Thu nhập trung bình kèm tần suất mua cao là nhóm khách hàng tiềm năng nhất. Thu nhập cao nhưng ít mua lại không mang tính tích cực.
- **Recency (Thời gian mua gần nhất)**: Khách hàng mua gần đây (recency thấp) có khả năng quay lại cao. Recency cao (lâu không mua) làm giảm xác suất.
- **Amount (Chi tiêu)**: Khách hàng chi tiêu cao có khả năng mua lại cao.
- **Loại sản phẩm**: Những khách hàng mua laptop có xu hướng mua lại.  

## 5. Khuyến nghị kinh doanh
- **Tập trung vào nhóm trung lưu – mua thường xuyên**: Đây là nhóm có xác suất quay lại cao nhất, cần duy trì bằng chương trình loyalty.
- **Chăm sóc nhóm chi tiêu cao nhưng ít mua**: Cần cá nhân hóa chiến dịch marketing, đưa ra gợi ý sản phẩm phù hợp hoặc ưu đãi đặc biệt để kích thích hành vi mua.
- **Giữ chân khách hàng có recency cao**: Tạo chiến dịch re-engagement (email, voucher) để kéo họ quay lại.
- **Khai thác nhóm khách hàng mua laptop**: Tạo bundle/cross-sell với sản phẩm liên quan để gia tăng giá trị vòng đời khách hàng.
- Cần tiếp tục cập nhật mô hình khi có dữ liệu mới để đảm bảo tính chính xác.

## 6. Ứng dụng Web
- Xây dựng app bằng **Streamlit**.
- Người dùng có thể:
  - Nhập dữ liệu thủ công qua form động.
  - Upload file CSV để dự đoán hàng loạt.
- Kết quả hiển thị: dự đoán nhãn + xác suất, và cho phép tải file kết quả.

