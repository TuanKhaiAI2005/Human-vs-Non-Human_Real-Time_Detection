import os

dataset_folder = r"..\dataset\train\not_human"  # relative path từ scripts/
dataset_folder_human = r"..\dataset\train\human"  # relative path từ scripts/
dataset_folder_val_nothuman = r"..\dataset\val\not_human"  # relative path từ scripts/
dataset_folder_val_human = r"..\dataset\val\human"  # relative path từ scripts/



val_human = 0
val_not_human = 0
total_images = 0
anhnguoi = 0

# Duyệt tất cả folder con
for root, dirs, files in os.walk(dataset_folder):
    images = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    total_images += len(images)

print(f"Tổng số ảnh trong not_human (có bao gồm folder con): {total_images}")

for root, dirs, files in os.walk(dataset_folder_human):
    images = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    anhnguoi += len(images)

print(f"Tổng số ảnh trong human (có bao gồm folder con): {anhnguoi}")

for root, dirs, files in os.walk(dataset_folder_val_nothuman):
    images = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    val_not_human += len(images)

print(f"Tổng số ảnh trong val_nothuman (có bao gồm folder con): {val_not_human}")

for root, dirs, files in os.walk(dataset_folder_val_human):
    images = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    val_human += len(images)

print(f"Tổng số ảnh trong val_human (có bao gồm folder con): {val_human}")


