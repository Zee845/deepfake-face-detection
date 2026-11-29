# train.py
# Trains the EfficientNetB3 deepfake face detector (same design as the original notebook).
# Run on Kaggle or Colab with a GPU, or locally if you have TensorFlow.
#
# Data layout (created by you or by the dataset download below):
#   DATA_DIR/real/*.jpg   DATA_DIR/fake/*.jpg
#
# Output: deepfake_cnn.h5 (the file app.py loads).

import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.regularizers import l2
from tensorflow.keras.utils import to_categorical

DATA_DIR = os.environ.get("DATA_DIR", "data")
OUT = os.environ.get("OUT_PATH", "deepfake_cnn.h5")
EPOCHS = int(os.environ.get("EPOCHS", 10))
IMG_SIZE = 224
BATCH = 16

# ---- load images: real = 0, fake = 1 (same order the app expects) ----
X, labels = [], []
for label, folder in [(0, "real"), (1, "fake")]:
    d = os.path.join(DATA_DIR, folder)
    for fname in os.listdir(d):
        img = cv2.imread(os.path.join(d, fname))  # BGR
        if img is None:
            continue
        X.append(cv2.resize(img, (IMG_SIZE, IMG_SIZE)))
        labels.append(label)

X = preprocess_input(np.array(X, dtype="float32"))
y = to_categorical(labels, 2)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("train:", len(X_train), "val:", len(X_val))

aug = ImageDataGenerator(rotation_range=15, width_shift_range=0.1, height_shift_range=0.1,
                         shear_range=0.1, zoom_range=0.1, horizontal_flip=True,
                         brightness_range=[0.8, 1.2], channel_shift_range=0.1)

# ---- model: EfficientNetB3 with the top 20 layers fine-tuned ----
base = EfficientNetB3(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
base.trainable = True
for layer in base.layers[:-20]:
    layer.trainable = False

inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = base(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu", kernel_regularizer=l2(0.01))(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)
outputs = Dense(2, activation="softmax")(x)
model = Model(inputs, outputs)
model.compile(optimizer="adam",
              loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
              metrics=["accuracy"])

callbacks = [
    ModelCheckpoint(OUT.replace(".h5", "_best.h5"), save_best_only=True),
    EarlyStopping(patience=10, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
]
cw = class_weight.compute_class_weight("balanced", classes=np.array([0, 1]), y=labels)
class_weights = {0: cw[0], 1: cw[1]}

history = model.fit(aug.flow(X_train, y_train, batch_size=BATCH),
                    validation_data=(X_val, y_val), epochs=EPOCHS,
                    callbacks=callbacks, class_weight=class_weights)
model.save(OUT)
print("saved", OUT, "| best val accuracy:", max(history.history["val_accuracy"]))
