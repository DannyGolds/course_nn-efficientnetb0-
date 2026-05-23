import tensorflow as tf
from tensorflow.keras import layers, models

def build_model(img_size=224):
    
    #Входной слой
    inputs = layers.Input(shape=(img_size, img_size, 3))
    
    #weights='imagenet' — используем предобученные веса
    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights='imagenet',
        pooling=None,
    )
    
    base_model._name = "efficientnetb0"  # Явно задаем имя для удобства доступа при fine-tuning

    # Жестко замораживаем базовую модель для этапа Warm-up
    base_model.trainable = False 

    base_features = base_model(inputs)

    #Новая голова для бинарной классификации
    x = layers.GlobalAveragePooling2D(name="global_average_pooling2d")(base_features)
    x = layers.BatchNormalization(name="batch_normalization")(x)
    x = layers.Dropout(0.3, name="dropout")(x)

    outputs = layers.Dense(1, activation='sigmoid', name="dense_classify")(x)
    
    model = models.Model(inputs, outputs)

    #Компилляция первого этапа с замороженной базой и шагом 1e-3 из-за замороженного бэкбона
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
    )

    return model



def fine_tune(model, layers_to_unfreeze=30):
    """
    Этап 2. Разморозка верхних слоев EfficientNetb0 и дообучение всей модели с очень маленьким шагом 1e-5.
    """
    #Находим слой EfficientNetB0 по имени и размораживаем его
    base_model = model.get_layer("efficientnetb0")
    base_model.trainable = True

    # Сначала замораживаем ВСЕ его внутренние слои
    for layer in base_model.layers:
        layer.trainable = False

    # Размораживаем только верхние layers_to_unfreeze слоев, остальные оставляем замороженными
    for layer in base_model.layers[:-layers_to_unfreeze]:
        layer.trainable = False


    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
    )

    return model