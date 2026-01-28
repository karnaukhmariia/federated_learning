
import tensorflow as tf


# FEDERATED PARAMS

NUM_CLIENTS = [5, 10, 20] # 10, 25, 50
N_ROUNDS = 20
METRICS = ['recall', 'precision', 'accuracy']




# GENERAL PARAMS

LEARNING_RATE = 1e-3
BATCH_SIZE = 128
EPOCHS = 1
DTYPE = tf.float32

# FED ROBUST PARAMS

AFFINE_LEARNING_RATE = 1e-4
LAMBDA_PENALTY = 1e-1

# MODEL ARCHITECTURES

MODEL_ARCHITECTURE_FAKE_DATASET = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(2,)), #SHAPE X
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(2, activation='softmax')
])

MODEL_ARCHITECTURE_RICE = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(10,)), #SHAPE X
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

MODEL_ARCHITECTURE_BANK = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(47,)), #SHAPE X
    tf.keras.layers.Dense(138, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(138, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

MODEL_ARCHITECTURE_SMOKING = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(25,)),
    tf.keras.layers.Dense(75, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(50, activation='relu'), 
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(25, activation='relu'),    
    tf.keras.layers.Dense(1, activation='sigmoid')
])