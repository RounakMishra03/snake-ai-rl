import torch
import random
import numpy as np
from collections import deque

from snake_game import SnakeGame
from model import Linear_QNet, QTrainer

MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001


class Agent:

    def __init__(self):

        self.n_games = 0

        self.epsilon = 0

        self.gamma = 0.9

        self.memory = deque(maxlen=MAX_MEMORY)

        self.model = Linear_QNet(11, 256, 3)

        self.trainer = QTrainer(
            self.model,
            lr=LR,
            gamma=self.gamma
        )

    # ----------------------------
    # STORE EXPERIENCE
    # ----------------------------

    def remember(self, state, action, reward, next_state, done):

        self.memory.append(
            (state, action, reward, next_state, done)
        )

    # ----------------------------
    # TRAIN LONG MEMORY
    # ----------------------------

    def train_long_memory(self):

        if len(self.memory) > BATCH_SIZE:

            mini_sample = random.sample(
                self.memory,
                BATCH_SIZE
            )

        else:

            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)

        self.trainer.train_step(
            states,
            actions,
            rewards,
            next_states,
            dones
        )

    # ----------------------------
    # TRAIN SHORT MEMORY
    # ----------------------------

    def train_short_memory(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        self.trainer.train_step(
            state,
            action,
            reward,
            next_state,
            done
        )

    # ----------------------------
    # GET ACTION
    # ----------------------------

    def get_action(self, state):

        # exploration vs exploitation
        self.epsilon = 80 - self.n_games

        final_move = [0, 0, 0]

        # random move
        if random.randint(0, 200) < self.epsilon:

            move = random.randint(0, 2)

            final_move[move] = 1

        # predicted move
        else:

            state0 = torch.tensor(state, dtype=torch.float)

            prediction = self.model(state0)

            move = torch.argmax(prediction).item()

            final_move[move] = 1

        return final_move


# =====================================
# TRAINING LOOP
# =====================================

def train():

    record = 0

    agent = Agent()

    game = SnakeGame()

    while True:

        # old state
        state_old = game.get_state()

        # get move
        final_move = agent.get_action(state_old)

        # perform move
        reward, done, score = game.play_step(final_move)

        # new state
        state_new = game.get_state()

        # train short memory
        agent.train_short_memory(
            state_old,
            final_move,
            reward,
            state_new,
            done
        )

        # remember
        agent.remember(
            state_old,
            final_move,
            reward,
            state_new,
            done
        )

        # if game over
        if done:

            # create new game
            game = SnakeGame()

            agent.n_games += 1

            # train long memory
            agent.train_long_memory()

            # save record
            if score > record:
                record = score

            print(
                'Game',
                agent.n_games,
                'Score',
                score,
                'Record:',
                record
            )


# =====================================
# START TRAINING
# =====================================

if __name__ == '__main__':

    train()