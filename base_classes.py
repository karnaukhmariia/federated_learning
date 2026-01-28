from abc import ABC
from abc import abstractmethod
import uuid
import tensorflow as tf
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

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
        self.class_weight_dict = self.get_class_weights()
    
    def get_dataset(self):
        dataset = tf.data.Dataset.from_tensor_slices(
            (tf.cast(self.X, DTYPE), self.y))
        dataset = dataset.shuffle(buffer_size=1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        return dataset
    

    def get_class_weights(self):

        unique, counts = np.unique(self.y, return_counts=True)
        client_class_distribution = counts / len(self.y) * 100 
        print(f'''
        Client {self.client_id}:
            proportion {int(self.proportion*100)} %
            class distribution: {dict(zip(map(int, unique), map(int, client_class_distribution)))}
        ''')
        class_weights = compute_class_weight('balanced', classes=np.unique(self.y), y=self.y)
        class_weight_dict = dict(enumerate(class_weights))
        
        if 0 not in class_weight_dict:
            class_weight_dict[0] = 0.0
        if 1 not in class_weight_dict:
            class_weight_dict[1] = 0.0

        return class_weight_dict
    
    def weighted_loss(self, y_true, y_pred):
        weights = tf.where(
            tf.equal(y_true, 1),
            self.class_weight_dict[1],
            self.class_weight_dict[0]
        )
        weights = tf.cast(weights, tf.float32)
        loss = self.loss_fn(y_true, y_pred)
        loss = tf.cast(loss, tf.float32)
        return tf.reduce_mean(loss * weights)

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

        self.optimizer = tf.keras.optimizers.SGD(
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
                'n_clients': len(self.clients),
                'round': round_,
                'loss': metrics["loss"],
                'recall': metrics["recall"]
            })
            print(f'Round {round_+1}/{n_rounds}-loss:{metrics["loss"]:.4f}-recall:{metrics["recall"]:.4f}')


    @abstractmethod
    def federated_learning(self, round_):
        pass


