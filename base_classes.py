from abc import ABC
from abc import abstractmethod
import uuid
import tensorflow as tf

from hyperparams import LEARNING_RATE, BATCH_SIZE, DTYPE, METRICS
from hyperparams import (
    MODEL_ARCHITECTURE_BANK
    , MODEL_ARCHITECTURE_RICE
    , MODEL_ARCHITECTURE_FAKE_DATASET
)

def get_model_architecture(dataset_name):
    if dataset_name == 'rice':
        return MODEL_ARCHITECTURE_RICE
    elif dataset_name == 'bank':
        return MODEL_ARCHITECTURE_BANK
    else:
        return MODEL_ARCHITECTURE_FAKE_DATASET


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

    def __init__(self, dataset_name, clients, X_train,  y_train):
        self.dataset_name = dataset_name
        self.clients = clients
        self.X_train = X_train
        self.y_train = y_train
        self.metrics = METRICS
        self.learning_rate = LEARNING_RATE

        self.rounds_report = []


        self.initialize()

    def initialize(self):
        # CategoricalCrossentropy
        self.loss_fn = tf.keras.losses.BinaryCrossentropy(
            from_logits=False)

        self.optimizer = tf.keras.optimizers.Adam(
            learning_rate=self.learning_rate)

        self._global_model = get_model_architecture(self.dataset_name)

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
            client.optimizer = tf.keras.optimizers.Adam(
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


