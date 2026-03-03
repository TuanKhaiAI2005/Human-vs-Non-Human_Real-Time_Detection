import cv2
import os
import time

# Tạo thư mục lưu ảnh
folder_name = "dataset_meo"
os.makedirs(folder_name, exist_ok=True)

# Danh sách 15 kiểu chụp
prompts = [
    "Nhìn thẳng",
    "Quay trái 30°",
    "Quay phải 30°",
    "Nhìn lên 20°",
    "Nhìn xuống 20°",
    "Nghiêng trái",
    "Nghiêng phải",
    "Đứng xa camera",
    "Đứng gần camera",
    "Ánh sáng mạnh",
    "Ánh sáng yếu",
    "Đeo kính (nếu có)",
    "Cười",
    "Mặt nghiêm túc",
    "Một góc khác bất kỳ"
]

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Không mở được camera!")
    exit()

print("=== BẮT ĐẦU CHỤP ẢNH ===")
print("Nhấn SPACE để chụp ảnh – Nhấn ESC để thoát\n")

for idx, text in enumerate(prompts):

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Không lấy được hình ảnh từ camera!")
            break

        # Hiển thị hướng dẫn lên màn hình
        guide = f"Ảnh {idx+1}/15 - {text}"
        cv2.putText(frame, guide, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Chup anh khuon mat", frame)

        key = cv2.waitKey(1)

        if key == 27:  # ESC
            cap.release()
            cv2.destroyAllWindows()
            exit()

        if key == 32:  # SPACE
            filename = os.path.join(folder_name, f"meo_{idx+1}.jpg")
            cv2.imwrite(filename, frame)
            print(f"Đã lưu: {filename}")
            time.sleep(0.5)
            break

print("\n=== HOÀN TẤT 15 ẢNH — GOOD JOB MEO ===")

cap.release()
cv2.destroyAllWindows()
