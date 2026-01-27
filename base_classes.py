from abc import ABC, abstractmethod
import uuid
import tensorflow as tf

from hyperparams import LEARNING_RATE, BATCH_SIZE, DTYPE, METRICS
from hyperparams import (
     MODEL_ARCHITECTURE_RICE
    , MODEL_ARCHITECTURE_FAKE_DATASET
    , MODEL_ARCHITECTURE_SMOKING
)

def get_model_architecture(dataset_name):
    if dataset_name == 'rice':
        return MODEL_ARCHITECTURE_RICE
    elif dataset_name == 'smoking':
        return MODEL_ARCHITECTURE_SMOKING
    else:
        return MODEL_ARCHITECTURE_FAKE_DATASET

# THIS WILL BE DEFINED FROM ACT 1,2,3
MODEL_ARCHITECTURE = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(2,)), #SHAPE X
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(2, activation='softmax')
    ])

class Client(ABC):

    def __init__(self, X, y, proportion):
        self.client_id = uuid.uuid4()
        self.X = X
        self.y = y
        self.proportion = proportion

    @abstractmethod
    def local_train(self, x_global, time_budget=None, epochs=10):
        pass

class Server(ABC):

    def __init__(self, clients, metric='accuracy', learning_rate=0.01):
        self.clients = clients
        self.metric = metric
        self.learning_rate = learning_rate

    def initialize(self):

        self.loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=False)

        self.optimizer = tf.keras.optimizers.SGD(
            learning_rate=self.learning_rate)

        self._global_model = MODEL_ARCHITECTURE

        self.initialize_clients()

        self._global_model.compile(
            loss=self.loss_fn,
            optimizer=self.optimizer,
            metrics=[self.metric]
        )
    
    @abstractmethod
    def federated_learning(self, n_rounds):
        pass

    def evaluate(self, X, y, verbose=0):
        return self._global_model.evaluate(X, y, verbose=verbose)



