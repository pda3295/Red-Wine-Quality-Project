import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix



def one_hot_encode(y):
    """Chuyển nhãn y thành dạng One-Hot vector"""
    unique_classes = np.unique(y)
    class_map = {val: i for i, val in enumerate(unique_classes)}
    y_mapped = np.array([class_map[val] for val in y])
    
    n_samples = len(y)
    n_classes = len(unique_classes)
    one_hot = np.zeros((n_samples, n_classes))
    one_hot[np.arange(n_samples), y_mapped] = 1
    return one_hot, unique_classes

def softmax(z):
    """Hàm Softmax: Chuyển điểm số thành xác suất"""
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def cross_entropy_loss(y_true, y_pred):
    """Hàm mất mát"""
    n_samples = y_true.shape[0]
    
    loss = -np.sum(y_true * np.log(y_pred + 1e-9)) / n_samples
    return loss

def standard_scaler(X):
    """Tự viết hàm chuẩn hóa (Z-score normalization)"""
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
   
    std[std == 0] = 1 
    X_scaled = (X - mean) / std
    return X_scaled, mean, std


url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
try:
    df = pd.read_csv(url, sep=';')
except Exception as e:
    print(f"Error reading CSV: {e}")
    exit()

X_raw = df.drop('quality', axis=1).values
y_raw = df['quality'].values

y_encoded, classes = one_hot_encode(y_raw)

np.random.seed(42)
indices = np.random.permutation(len(X_raw))
split_idx = int(len(X_raw) * 0.8)

train_idx, test_idx = indices[:split_idx], indices[split_idx:]
X_train_raw, X_test_raw = X_raw[train_idx], X_raw[test_idx]
y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]

# Tính CHỈ trên tập Train
mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)
std[std == 0] = 1 

X_train = (X_train_raw - mean) / std
X_test = (X_test_raw - mean) / std


n_features = X_train.shape[1]
n_classes = y_train.shape[1]

W = np.random.randn(n_features, n_classes) * 0.01 
b = np.zeros((1, n_classes))

learning_rate = 0.1
epochs = 5000
loss_history = []

print("Dang huan luyen (Gradient Descent)...")
for epoch in range(epochs):
    z = np.dot(X_train, W) + b
    y_pred = softmax(z)
    
    m = X_train.shape[0]
    dz = y_pred - y_train 
    
    dw = (1/m) * np.dot(X_train.T, dz)
    db = (1/m) * np.sum(dz, axis=0, keepdims=True)
    
    # Cập nhật trọng số
    W = W - learning_rate * dw
    b = b - learning_rate * db
    
    # Lưu loss
    if epoch % 100 == 0:
        loss = cross_entropy_loss(y_train, y_pred)
        loss_history.append(loss)
        if epoch % 1000 == 0:
            print(f"Epoch {epoch}: Loss = {loss:.4f}")


# Dự đoán trên tập Test
z_test = np.dot(X_test, W) + b
y_prob_test = softmax(z_test)

y_pred_class = np.argmax(y_prob_test, axis=1)
y_true_class = np.argmax(y_test, axis=1)

acc = np.mean(y_pred_class == y_true_class)
print(f"\n[DONE] Hoan tat! Do chinh xac tren tap Test: {acc*100:.2f}%")


y_pred_labels = classes[y_pred_class]
y_true_labels = classes[y_true_class]

print("\n--- Bao cao chi tiet (Classification Report) ---")
print(classification_report(y_true_labels, y_pred_labels, zero_division=0))

print("\n--- Ma tran nham lan (Confusion Matrix) ---")
cm = confusion_matrix(y_true_labels, y_pred_labels)
print(cm)

# --- VẼ BIỂU ĐỒ (VISUALIZATION) ---
plt.figure(figsize=(18, 6))

# 1. Phân bố dữ liệu (Data Distribution)
unique, counts = np.unique(y_raw, return_counts=True)
plt.subplot(1, 3, 1)
plt.bar(unique, counts, color='teal', alpha=0.7)
plt.title("Phan bo du lieu (Data Distribution)")
plt.xlabel("Chat luong ruou (Quality)")
plt.ylabel("So luong mau (Count)")
plt.grid(axis='y', linestyle='--', alpha=0.5)

# 2. Biểu đồ đường đi (Loss Curve)
plt.subplot(1, 3, 2)
plt.plot(loss_history, color='red', linewidth=2)
plt.title("Huan luyen Gradient Descent (Loss Curve)")
plt.xlabel("So vong lap (x100)")
plt.ylabel("Loss (Mat mat)")
plt.grid(True, linestyle='--', alpha=0.6)

# 3. Ma trận nhầm lẫn (Confusion Matrix Heatmap)
plt.subplot(1, 3, 3)
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Ma tran nham lan (Confusion Matrix)")
plt.colorbar()
tick_marks = np.arange(len(classes))
plt.xticks(tick_marks, classes)
plt.yticks(tick_marks, classes)

# Thêm số liệu vào ô
thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

plt.ylabel('Nhan thuc te (True Label)')
plt.xlabel('Nhan du doan (Predicted Label)')
plt.tight_layout()
print("Dang hien thi bieu do...")
plt.show()
