import tensorflow as tf
import pandas as pd
import os
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Paths
DATA_DIR = "data"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
LABELS_FILE = os.path.join(DATA_DIR, "labels.csv")

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 3   # keep small first (later we increase)

print("Loading labels...")
labels_df = pd.read_csv(LABELS_FILE)

# Create filename column
labels_df["id"] = labels_df["id"] + ".jpg"

# Image generator
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_gen = datagen.flow_from_dataframe(
    dataframe=labels_df,
    directory=TRAIN_DIR,
    x_col="id",
    y_col="breed",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

val_gen = datagen.flow_from_dataframe(
    dataframe=labels_df,
    directory=TRAIN_DIR,
    x_col="id",
    y_col="breed",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

print("Building model...")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224,224,3)
)

x = base_model.output
x = GlobalAveragePooling2D()(x)
predictions = Dense(len(train_gen.class_indices), activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("Training started...")
model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS
)

os.makedirs("model", exist_ok=True)
model.save("model/dogbreed.h5")
import json

# Save class names
with open("model/class_names.json", "w") as f:
    json.dump(list(train_gen.class_indices.keys()), f)

print("Class names saved!")


print("✅ Training complete and model saved!")
