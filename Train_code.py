import os
import librosa
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.utils import to_categorical

# =========================
# DATASET PATH
# =========================
dataset_path = r"C:\Users\Maran\OneDrive\Desktop\Air Leakage Detection\dataset"

# =========================
# LABELS
# =========================
labels = [
    "air_leakage",
    "background",
    "human_voice",
    "machinery"
]

X = []
y = []

print("\n========================")
print("LOADING DATASET...")
print("========================\n")

# =========================
# LOAD AUDIO FILES
# =========================
for index, label in enumerate(labels):

    folder = os.path.join(dataset_path, label)

    # CHECK FOLDER EXISTS
    if not os.path.exists(folder):

        print(f"Folder Missing: {folder}")

        continue

    print(f"\nReading Folder: {label}")

    for file in os.listdir(folder):

        if file.endswith(".wav"):

            try:

                path = os.path.join(folder, file)

                # LOAD AUDIO
                audio, sr = librosa.load(
                    path,
                    sr=16000
                )

                # MFCC FEATURE EXTRACTION
                mfcc = librosa.feature.mfcc(
                    y=audio,
                    sr=sr,
                    n_mfcc=40
                )

                # MEAN MFCC
                mfcc = np.mean(
                    mfcc.T,
                    axis=0
                )

                # STORE DATA
                X.append(mfcc)

                y.append(index)

                print(f"Loaded: {file}")

            except Exception as e:

                print(f"\nError Loading File: {file}")
                print(e)

# =========================
# CHECK DATASET
# =========================
if len(X) == 0:

    print("\nNO WAV FILES FOUND!")
    print("Add WAV files inside dataset folders.")

    exit()

# =========================
# CONVERT TO NUMPY
# =========================
X = np.array(X)

# =========================
# FIND USED CLASSES
# =========================
unique_classes = np.unique(y)

print("\nUsed Classes:", unique_classes)

# =========================
# FIX LABEL INDEXES
# =========================
label_map = {}

new_y = []

for new_index, old_index in enumerate(unique_classes):

    label_map[old_index] = new_index

print("\nLabel Mapping:")
print(label_map)

for old_label in y:

    new_y.append(label_map[old_label])

y = np.array(new_y)

# =========================
# TOTAL CLASSES
# =========================
num_classes = len(np.unique(y))

print("\n========================")
print("DATASET LOADED")
print("========================")
print("Total Samples :", len(X))
print("Total Classes :", num_classes)
print("========================\n")

# =========================
# ONE HOT ENCODING
# =========================
y = to_categorical(
    y,
    num_classes=num_classes
)

# =========================
# AI MODEL
# =========================
model = Sequential()

# INPUT LAYER
model.add(Input(shape=(40,)))

# HIDDEN LAYER 1
model.add(Dense(
    128,
    activation='relu'
))

# HIDDEN LAYER 2
model.add(Dense(
    64,
    activation='relu'
))

# OUTPUT LAYER
model.add(Dense(
    num_classes,
    activation='softmax'
))

# =========================
# COMPILE MODEL
# =========================
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n========================")
print("TRAINING STARTED...")
print("========================\n")

# =========================
# TRAIN MODEL
# =========================
model.fit(
    X,
    y,
    epochs=25,
    batch_size=8
)

# =========================
# CREATE MODEL FOLDER
# =========================
model_folder = r"C:\Users\Maran\OneDrive\Desktop\Air Leakage Detection\model"

os.makedirs(
    model_folder,
    exist_ok=True
)

# =========================
# SAVE MODEL
# =========================
model_path = os.path.join(
    model_folder,
    "sound_detector.keras"
)

model.save(model_path)

print("\n========================")
print("MODEL TRAINED SUCCESSFULLY")
print("========================")
print("MODEL SAVED AT:")
print(model_path)
print("========================")
