import sys
import os
# Находим корень проекта динамически
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
from utils.gradcam_utils import make_gradcam_heatmap, overlay_heatmap
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import cv2
from matplotlib import pyplot as plt
import pickle
import seaborn as sns



# Собираем правильные пути
MODEL_PATH = os.path.join(ROOT_DIR, "models", "efficientnet_model.keras")
UTILS_DIR = os.path.join(ROOT_DIR, "utils")

# Загружаем модель
model = tf.keras.models.load_model(MODEL_PATH)

tab1, tab2 = st.tabs(["🔍 Анализ изображения", "📊 Метрики модели"])

with tab1:
    st.title("Детекция фотошопа (EfficientNetB0 + Grad-CAM)")
    uploaded = st.file_uploader("Загрузите изображение", type=["jpg", "png"])

    if uploaded:
        # 1. Загружаем и сохраняем оригинальный numpy-массив для вывода на экран
        img = Image.open(uploaded).convert("RGB")
        img_np = np.array(img)

        # 2. Строгое изменение размера и подготовка вектора
        img_resized = img.resize((224, 224))
        
        img_array = np.array(img_resized, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)  # Становится (1, 224, 224, 3)

        # 3. Получаем предсказание ДО Grad-CAM, чтобы проверить, что модель вообще видит
        prediction_score = model.predict(img_array)[0][0]

        # 4. Генерируем тепловую карту Grad-CAM
        try:
            heatmap = make_gradcam_heatmap(img_array, model)
            
            # Конвертируем оригинал в BGR для OpenCV
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            result_bgr = overlay_heatmap(img_bgr, heatmap)
            # Возвращаем в RGB для Streamlit
            result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
        except Exception as e:
            # На случай, если функция gradcam совсем падает, приложение не закроется
            st.error(f"Ошибка генерации Grad-CAM: {e}")
            result_rgb = img_np

        # 5. Отрисовка интерфейса
        col1, col2 = st.columns(2)
        with col1:
            st.image(img_np, caption="Оригинальное изображение", use_container_width=True)
        with col2:
            st.image(result_rgb, caption="Grad-CAM (Зоны манипуляций)", use_container_width=True)
            st.write(f"### Вероятность манипуляции: {prediction_score:.4f}")
            
            # Порог детекции (0.5)
            if prediction_score > 0.5:
                st.error("🚨 ВНИМАНИЕ: Обнаружены следы графического редактирования!")
            else:
                st.success("✅ Изображение идентифицировано как оригинальное.")

with tab2:
    st.header("📊 Метрики модели")

    # Загружаем историю и метрики из папки utils по относительным путям
    with open(os.path.join(UTILS_DIR, "history.pkl"), "rb") as f:
        history = pickle.load(f)

    y_true = np.load(os.path.join(UTILS_DIR, "y_true.npy"))
    y_pred_proba = np.load(os.path.join(UTILS_DIR, "y_pred_proba.npy"))
    y_pred = (y_pred_proba > 0.5).astype(int)

    # --- Графики Accuracy и Loss ---
    st.subheader("Графики Accuracy и Loss")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    ax[0].plot(history["accuracy"], label="train acc")
    ax[0].plot(history["val_accuracy"], label="val acc")
    ax[0].set_title("Accuracy")
    ax[0].legend()

    ax[1].plot(history["loss"], label="train loss")
    ax[1].plot(history["val_loss"], label="val loss")
    ax[1].set_title("Loss")
    ax[1].legend()
    st.pyplot(fig)

    # --- Confusion Matrix ---
    st.subheader("Матрица ошибок")
    cm = confusion_matrix(y_true, y_pred)
    fig_cm, ax_cm = plt.subplots(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax_cm)
    ax_cm.set_xlabel("Предсказано")
    ax_cm.set_ylabel("Истинно")
    st.pyplot(fig_cm)

    # --- Classification Report ---
    st.subheader("Classification Report")
    report = classification_report(y_true, y_pred, target_names=["Оригинал", "Манипуляция"])
    st.text(report)

    # --- ROC Curve ---
    st.subheader("ROC-кривая")
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    fig_roc, ax_roc = plt.subplots(figsize=(5, 5))
    ax_roc.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    ax_roc.plot([0, 1], [0, 1], "k--")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve")
    ax_roc.legend()
    st.pyplot(fig_roc)