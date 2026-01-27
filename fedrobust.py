import tensorflow as tf
from base_classes import Client, Server
from hyperparams import (
    LEARNING_RATE
    , EPOCHS
    , AFFINE_LEARNING_RATE
    , LAMBDA_PENALTY
)
from concurrent.futures import ThreadPoolExecutor

DTYPE = tf.float32

class FedRobustClient(Client):

    def __init__(self, X, y, proportion):
        super().__init__(X, y, proportion)

        self.model = None
        self.loss_fn = None
        self.optimizer = None

        self.lambda_diag = tf.Variable(
            tf.ones([X.shape[-1]], dtype=DTYPE),
            trainable=True
        )
        self.delta = tf.Variable(
            tf.zeros([X.shape[-1]], dtype=DTYPE),
            trainable=True
        )

        self.lambda_penalty = LAMBDA_PENALTY
        self.affine_learning_rate = AFFINE_LEARNING_RATE
        self.learning_rate = LEARNING_RATE
        self.losses = []

    def affine_transform(self, x):
        '''
        This thing distorts the input and adds bias!
        '''
        return x * self.lambda_diag + self.delta
    
    def ascend_affine_params(self, x, y):

        with tf.GradientTape() as tape:
            x_adv = self.affine_transform(x)
            y_pred = self.model(x_adv, training=True)
            loss = self.loss_fn(y, y_pred)

            # this is second and third term of the equation
            penalty = self.lambda_penalty * (
                tf.reduce_sum(tf.square(self.lambda_diag - 1.0)) +
                tf.reduce_sum(tf.square(self.delta))
            )

            adv_objective = loss - penalty

        grads_affine = tape.gradient(
            adv_objective,
            [self.lambda_diag, self.delta]
        )

        # Here we do ascent on affine params
        self.lambda_diag.assign_add(
            self.affine_learning_rate * grads_affine[0]
        )
        self.delta.assign_add(
            self.affine_learning_rate * grads_affine[1]
        )

    def descend_model_params(self, x, y):

        with tf.GradientTape() as tape:
            x_adv = self.affine_transform(x)
            y_pred = self.model(x_adv, training=True)
            loss = self.weighted_loss(y, y_pred)

        grads_model = tape.gradient(
            loss,
            self.model.trainable_variables
        )
        self.losses.append(loss.numpy())

        for var, grad in zip(self.model.trainable_variables, grads_model):
            var.assign_sub(self.learning_rate * grad)

    def local_train(self):
        for epoch in range(EPOCHS):
            for x, y in self.dataset:
                self.ascend_affine_params(x, y)
                self.descend_model_params(x, y)
        


class FedRobustServer(Server):
    
    def __init__(self, dataset_name, clients, X_train, y_train):
        super().__init__(dataset_name, clients, X_train, y_train)
        self.comm_period = 2


    def federated_learning(self, round_):

        with ThreadPoolExecutor() as executor:
            executor.map(lambda client: client.local_train(), self.clients)

        if (round_ + 1) % self.comm_period == 0:
            self.aggregate()


    def aggregate(self):
        new_weights = []

        client_weights = [c.model.get_weights() for c in self.clients]
        new_weights = [tf.reduce_mean(tf.stack(w, axis=0), axis=0) for w in zip(*client_weights)]
        self._global_model.set_weights(new_weights)

        self._global_model.set_weights(new_weights)
