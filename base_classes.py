from abc import ABC
from abc import abstractmethod
import uuid
import tensorflow as tf

from hyperparams import LEARNING_RATE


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

    def __init__(self, clients, metric='f1_score', learning_rate=LEARNING_RATE):
        self.clients = clients
        self.metric = metric
        self.learning_rate = learning_rate

        self.initialize()

    def initialize(self):

        self.loss_fn = tf.keras.losses.CategoricalCrossentropy(
            from_logits=False)

        self.optimizer = tf.keras.optimizers.SGD(
            learning_rate=self.learning_rate)

        self._global_model = MODEL_ARCHITECTURE

        self.initialize_clients()

        if type(self.metric) == str:
            self.metric = tf.keras.metrics.get(self.metric)
        

        self._global_model.compile(
            loss=self.loss_fn,
            optimizer=self.optimizer,
            metrics=['recall', 'precision', 'accuracy']
        )

    def initialize_clients(self):
        for client in self.clients:
            client.model = tf.keras.models.clone_model(self._global_model)
            client.model.set_weights(self._global_model.get_weights())
            client.optimizer = tf.keras.optimizers.SGD(
                learning_rate=self.learning_rate)
            client.loss_fn = self.loss_fn

    def evaluate(self, X, y, verbose=0):    
        return self._global_model.evaluate(X, y, verbose=verbose, return_dict=True)

    @abstractmethod
    def federated_learning(self, n_rounds):
        pass


