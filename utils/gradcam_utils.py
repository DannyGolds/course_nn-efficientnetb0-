import tensorflow as tf
import numpy as np
import cv2

def make_gradcam_heatmap(img_array, model, last_conv_layer_name="top_activation"):
    # 1. Находим саму подмодель EfficientNet внутри твоей общей модели
    # Обычно она называется 'efficientnetb0'
    base_model = model.get_layer("efficientnetb0")
    
    # 2. Создаем промежуточную модель ТОЛЬКО для EfficientNet
    # Она берет вход EfficientNet и выводит ее последний сверточный слой
    inner_conv_layer = base_model.get_layer(last_conv_layer_name)
    efficientnet_grad_model = tf.keras.Model(
        [base_model.inputs], 
        [inner_conv_layer.output, base_model.output]
    )
    
    # 3. Теперь связываем это с «головой» твоей модели (Classifier)
    # Чтобы градиенты текли от самого финального выхода через голову внутрь сверток
    with tf.GradientTape() as tape:
        # Пропускаем картинку через EfficientNet часть
        conv_outputs, base_outputs = efficientnet_grad_model(img_array)
        
        # Пропускаем результат дальше через слои твоей головы (вспомни, какие слои у тебя в модели)
        # Если у тебя после efficientnetb0 идет слои GlobalAveragePooling и Dense, воссоздаем их:
        x = model.get_layer("global_average_pooling2d")(base_outputs) if "global_average_pooling2d" in [l.name for l in model.layers] else base_outputs
        
        # Ищем финальный слой классификации (обычно 'dense' или как-то так)
        # Вместо этого можно просто взять финальный предсказательный слой твоей модели
        preds = model.layers[-1](x)
        
        # Нам нужен логгит/выход для класса "Манипуляция"
        top_pred_index = tf.argmax(preds[0])
        top_class_channel = preds[:, top_pred_index]

    # 4. Считаем градиенты относительно выхода сверточного слоя
    grads = tape.gradient(top_class_channel, conv_outputs)

    # 5. Усредняем градиенты по пикселям (Global Average Pooling градиентов)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # 6. Взвешиваем карту активации слоев полученными градиентами
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # 7. Нормализуем тепловую карту для вывода
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def overlay_heatmap(img, heatmap, alpha=0.4):
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    output = cv2.addWeighted(img, 1 - alpha, heatmap, alpha, 0)
    return output