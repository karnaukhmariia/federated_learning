from abc import ABC
from abc import abstractmethod
import uuid
import tensorflow as tf

from hyperparams import LEARNING_RATE, BATCH_SIZE, DTYPE, METRICS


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

        self.model = None
        self.loss_fn = None
        self.optimizer = None
        self.dataset = self.get_dataset()
    
    def get_dataset(self):
        dataset = tf.data.Dataset.from_tensor_slices(
            (tf.cast(self.X, DTYPE), self.y))
        dataset = dataset.shuffle(buffer_size=1000).batch(BATCH_SIZE)
        return dataset

    @abstractmethod
    def local_train(self):
        pass

class Server(ABC):

    def __init__(self, clients, X_train,  y_train):
        self.clients = clients
        self.X_train = X_train
        self.y_train = y_train
        self.metrics = METRICS
        self.learning_rate = LEARNING_RATE

        self.rounds_report = []


        self.initialize()

    def initialize(self):

        self.loss_fn = tf.keras.losses.CategoricalCrossentropy(
            from_logits=False)

        self.optimizer = tf.keras.optimizers.SGD(
            learning_rate=self.learning_rate)

        self._global_model = MODEL_ARCHITECTURE

        self.initialize_clients()

        self._global_model.compile(
            loss=self.loss_fn,
            optimizer=self.optimizer,
            metrics=self.metrics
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

    
    def broadcast_weights(self):
        x_global = self._global_model.get_weights()
        for client in self.clients:
            client.model.set_weights(x_global)


    def global_train(self, n_rounds):

        for round_ in range(n_rounds):

            self.federated_learning(round_)
            self.broadcast_weights()

            metrics = self.evaluate(self.X_train, self.y_train, verbose=0)
            self.rounds_report.append({
                'server_type': self.__class__.__name__,
                'round': round_,
                'loss': metrics["loss"],
                'recall': metrics["recall"]
            })
            print(f'Round {round_+1}/{n_rounds}-loss:{metrics["loss"]:.4f}-recall:{metrics["recall"]:.4f}')


    @abstractmethod
    def federated_learning(self, round_):
        pass


