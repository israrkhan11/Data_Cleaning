# =========================
# 1. IMPORT LIBRARIES
# =========================

import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE


# =========================
# 2. LOAD DATA
# =========================

df = pd.read_excel(
    r"F:\cyber and cloud\sir zohaib project\bank_normalized2.xlsx"
)

print(df.shape)
print(df.head())


# =========================
# 3. SEPARATE FEATURES AND TARGET
# =========================

X = df.drop("y", axis=1)
y = df["y"]


# =========================
# 4. SPLIT DATA
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# =========================
# 5. BALANCE TRAINING DATA
# =========================

smote = SMOTE(random_state=8)

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train,
    y_train
)

print("Before SMOTE:")
print(y_train.value_counts())

print("\nAfter SMOTE:")
print(y_train_balanced.value_counts())


# =========================
# 6. BUILD NEURAL NETWORK
# =========================

model = tf.keras.Sequential([
    tf.keras.layers.Dense(
        10,
        activation="relu",
        input_shape=(X_train_balanced.shape[1],)
    ),

    tf.keras.layers.Dense(
        10,
        activation="linear"
    ),

    tf.keras.layers.Dense(
        10,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        10,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )
])


# # =========================
# # 7. COMPILE MODEL
# # =========================

# model.compile(
#     loss="mse",
#     optimizer="adam"
# )

# model.summary()


# # =========================
# # 8. TRAIN MODEL
# # =========================

# history = model.fit(
#     X_train_balanced,
#     y_train_balanced,
#     epochs=10,
#     batch_size=128,
#     validation_split=0.20
# )


# # =========================
# # 9. PLOT TRAINING
# # =========================

# plt.plot(history.history["loss"], label="Training Loss")
# plt.plot(history.history["val_loss"], label="Validation Loss")

# plt.xlabel("Epoch")
# plt.ylabel("Loss")
# plt.title("Training and Validation Loss")
# plt.legend()
# plt.show()


# # =========================
# # 10. MAKE PREDICTIONS
# # =========================

# probabilities = model.predict(X_test)

# y_pred = (probabilities > 0.5).astype(int)


# # =========================
# # 11. CONFUSION MATRIX
# # =========================

# cm = confusion_matrix(y_test, y_pred)

# sns.heatmap(
#     cm,
#     annot=True,
#     fmt="g"
# )

# plt.xlabel("Predicted")
# plt.ylabel("Actual")
# plt.title("Confusion Matrix")
# plt.show()


# # =========================
# # 12. EVALUATION
# # =========================

# accuracy = accuracy_score(y_test, y_pred)
# recall = recall_score(y_test, y_pred)
# f1 = f1_score(y_test, y_pred)

# print("Accuracy:", accuracy)
# print("Recall:", recall)
# print("F1 Score:", f1)