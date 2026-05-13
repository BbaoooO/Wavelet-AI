"""MNIST CNN training script

Mục tiêu:
- Chỉ dùng 1 CNN duy nhất cho deep learning.
- Không dùng pretrained model.
- Tối ưu accuracy cho MNIST bằng các kỹ thuật thường hiệu quả nhất:
  - chuẩn hóa dữ liệu
  - data augmentation nhẹ
  - CNN nhiều block Conv + BatchNorm + ReLU
  - Dropout chống overfit
  - learning-rate schedule
  - early stopping
  - model checkpoint
  - test-time augmentation nhẹ khi suy luận

Ghi chú cho người đọc:
- PCA không được dùng trong pipeline chính của CNN này vì PCA thường làm mất cấu trúc không gian 2D của ảnh.
- Nếu thầy yêu cầu PCA để so sánh, bạn có thể dùng nó ở một mô hình cổ điển riêng, nhưng không nên đưa vào CNN chính nếu mục tiêu là accuracy cao nhất.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ------------------------------------------------------------
# 1) Cố định seed để kết quả ổn định hơn giữa các lần chạy.
# ------------------------------------------------------------
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ------------------------------------------------------------
# 2) Cấu hình chung.
#    Bạn có thể chỉnh BATCH_SIZE / EPOCHS / VALIDATION_SPLIT nếu muốn.
# ------------------------------------------------------------
@dataclass
class Config:
    batch_size: int = 128
    epochs: int = 50
    validation_split: float = 0.1
    label_smoothing: float = 0.02
    model_dir: str = "artifacts"
    model_name: str = "mnist_best.keras"
    submission_name: str = "submission.csv"


CFG = Config()
ARTIFACTS_DIR = Path(CFG.model_dir)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
BEST_MODEL_PATH = ARTIFACTS_DIR / CFG.model_name
SUBMISSION_PATH = ARTIFACTS_DIR / CFG.submission_name


# ------------------------------------------------------------
# 3) Tải dữ liệu MNIST từ Keras.
#    Dữ liệu gốc là ảnh 28x28 grayscale và nhãn 0-9.
# ------------------------------------------------------------
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()


# ------------------------------------------------------------
# 4) Tiền xử lý ảnh.
#    - Thêm chiều kênh để CNN hiểu đây là ảnh grayscale.
#    - Chuẩn hóa về [0, 1] để training ổn định hơn.
# ------------------------------------------------------------
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

# One-hot hóa nhãn để dùng CategoricalCrossentropy có label smoothing.
# Cách này giữ nguyên CNN, chỉ đổi format của target để loss hoạt động tốt hơn.
y_train_one_hot = keras.utils.to_categorical(y_train, num_classes=10)
y_test_one_hot = keras.utils.to_categorical(y_test, num_classes=10)


# ------------------------------------------------------------
# 5) Data augmentation nhẹ.
#    Mục tiêu là tăng khả năng tổng quát hóa mà không phá hình digit.
#    Dùng dịch chuyển và zoom nhỏ, không augment quá mạnh vì MNIST rất đơn giản.
# ------------------------------------------------------------
augmentation = keras.Sequential(
    [
        layers.RandomTranslation(height_factor=0.05, width_factor=0.05, seed=SEED),
        layers.RandomRotation(factor=0.05, fill_mode="constant", seed=SEED),
        layers.RandomZoom(height_factor=0.05, width_factor=0.05, seed=SEED),
    ],
    name="augmentation",
)


# ------------------------------------------------------------
# 6) Xây dựng CNN.
#    Cấu trúc: Conv -> BatchNorm -> ReLU lặp lại nhiều lần.
#    Lý do:
#    - Conv học đặc trưng cục bộ của nét chữ.
#    - BatchNorm giúp train ổn định và nhanh hơn.
#    - ReLU tạo tính phi tuyến.
#    - MaxPooling giảm kích thước và tăng tính bất biến.
#    - Dropout giảm overfitting.
#    - GlobalAveragePooling2D thay Dense lớn để giảm tham số không cần thiết.
# ------------------------------------------------------------
def conv_block(x: tf.Tensor, filters: int, dropout_rate: float) -> tf.Tensor:
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(dropout_rate)(x)
    return x


inputs = keras.Input(shape=(28, 28, 1), name="image")
x = augmentation(inputs)

x = conv_block(x, 32, 0.20)
x = conv_block(x, 64, 0.25)
x = conv_block(x, 128, 0.30)

# Một conv cuối giúp học thêm đặc trưng ở mức cao trước khi gom toàn cục.
x = layers.Conv2D(256, 3, padding="same", use_bias=False)(x)
x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)

# GlobalAveragePooling2D thay cho Flatten để giảm overfit và số tham số.
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.35)(x)

# Dense cuối cùng chỉ là lớp phân loại 10 chữ số.
outputs = layers.Dense(10, activation="softmax", name="digit_classification")(x)

model = keras.Model(inputs=inputs, outputs=outputs, name="mnist_cnn")


# ------------------------------------------------------------
# 7) Compile model.
#    - AdamW có weight decay để regularization nhẹ.
#    - Label smoothing làm model bớt quá tự tin, đôi khi tăng generalization.
# ------------------------------------------------------------
try:
    optimizer = keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4)
except AttributeError:
    # Nếu TensorFlow/Keras bản cũ không có AdamW thì fallback về Adam.
    optimizer = keras.optimizers.Adam(learning_rate=1e-3)

loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=CFG.label_smoothing)
model.compile(
    optimizer=optimizer,  #AdamW hoặc adam
    loss=loss_fn, #CategoricalCrossentropy
    metrics=["accuracy"],
)

model.summary()


# ------------------------------------------------------------
# 8) Callback.
#    - ModelCheckpoint: lưu model tốt nhất theo validation accuracy.
#    - ReduceLROnPlateau: giảm learning rate khi validation bị chững.
#    - EarlyStopping: dừng sớm nếu không còn cải thiện.
# ------------------------------------------------------------
callbacks = [
    keras.callbacks.ModelCheckpoint(
        filepath=str(BEST_MODEL_PATH),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        save_weights_only=False,
        verbose=1,
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_accuracy",
        mode="max",
        factor=0.3,
        patience=3,
        min_lr=1e-6,
        verbose=1,
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=8,
        restore_best_weights=True,
        verbose=1,
    ),
]


# ------------------------------------------------------------
# 9) Train.
#    validation_split chỉ lấy từ train để đánh giá trong quá trình học.
# ------------------------------------------------------------
history = model.fit(
    x_train,
    y_train_one_hot,
    batch_size=CFG.batch_size,
    epochs=CFG.epochs,
    validation_split=CFG.validation_split,
    callbacks=callbacks,
    verbose=2,
)
#đánh giá quá trình học bằng cách sau mỗi epoch lấy ra 10% chưa train để test tổng cộng lập đi
#lâp lại422 lần (60000 chia 128)

# ------------------------------------------------------------
# 10) Đánh giá trên test gốc.
# ------------------------------------------------------------
print("\nEvaluating best model on test set...")
best_model = keras.models.load_model(BEST_MODEL_PATH)
test_loss, test_accuracy = best_model.evaluate(x_test, y_test_one_hot, verbose=0)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4%}")


# ------------------------------------------------------------
# 11) Test-time augmentation nhẹ.
#     Ý tưởng: dự đoán nhiều biến thể nhẹ của cùng 1 ảnh rồi lấy trung bình xác suất.
#     Đây vẫn là cùng một CNN, không phải ensemble nhiều model.
# ------------------------------------------------------------
def tta_predict_proba(model: keras.Model, images: np.ndarray, n_augments: int = 10) -> np.ndarray: #tăng từ int 5 -> 10
    predictions = []
    for _ in range(n_augments):
        augmented_images = augmentation(images, training=True)
        predictions.append(model.predict(augmented_images, verbose=0))
    return np.mean(predictions, axis=0)


# ------------------------------------------------------------
# 12) Tạo submission cho Kaggle Digit Recognizer.
#     Kaggle input thường có test.csv với 784 cột pixel.
# ------------------------------------------------------------
def build_submission(model: keras.Model) -> Path:
    candidate_paths = [
        Path("input") / "test.csv",
        Path("..") / "input" / "test.csv",
        Path("test.csv"),
    ]

    test_csv_path = next((path for path in candidate_paths if path.exists()), None)
    if test_csv_path is None:
        print("Không tìm thấy test.csv, bỏ qua bước tạo submission.")
        return SUBMISSION_PATH

    test_df = pd.read_csv(test_csv_path)
    test_images = test_df.values.astype("float32") / 255.0
    test_images = test_images.reshape(-1, 28, 28, 1)

    probs = tta_predict_proba(model, test_images, n_augments=5)
    preds = np.argmax(probs, axis=1)

    submission = pd.DataFrame({"ImageId": np.arange(1, len(preds) + 1), "Label": preds})
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"Đã lưu submission tại: {SUBMISSION_PATH}")
    return SUBMISSION_PATH


if __name__ == "__main__":
    print("\nTraining history keys:", history.history.keys())
    build_submission(best_model)
