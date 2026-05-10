import pygame
import random
import numpy as np
from enum import Enum
from collections import namedtuple

pygame.init()

font = pygame.font.SysFont('arial', 25)

# Directions
class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4

# Point structure
Point = namedtuple('Point', 'x, y')

# Colors
WHITE = (255, 255, 255)
RED = (200, 0, 0)
BLUE1 = (0, 0, 255)
BLUE2 = (0, 100, 255)
BLACK = (0, 0, 0)

BLOCK_SIZE = 20
SPEED = 10


class SnakeGame:

    def __init__(self, w=640, h=480):

        self.w = w
        self.h = h

        # display
        self.display = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption('Snake AI')

        self.clock = pygame.time.Clock()

        # initial direction
        self.direction = Direction.RIGHT

        # snake head
        self.head = Point(self.w // 2, self.h // 2)

        # snake body
        self.snake = [
            self.head,
            Point(self.head.x - BLOCK_SIZE, self.head.y),
            Point(self.head.x - (2 * BLOCK_SIZE), self.head.y)
        ]

        self.score = 0
        self.food = None

        self._place_food()

    # ---------------------------------
    # FOOD
    # ---------------------------------

    def _place_food(self):

        x = random.randint(0, (self.w - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        y = random.randint(0, (self.h - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE

        self.food = Point(x, y)

        if self.food in self.snake:
            self._place_food()

    # ---------------------------------
    # PLAY ONE STEP
    # ---------------------------------

    def play_step(self, action):

        # close button
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()

        # move snake
        self._move(action)

        # add new head
        self.snake.insert(0, self.head)

        # check collision
        reward = 0
        game_over = False

        if self._is_collision():

            reward = -10
            game_over = True

            return reward, game_over, self.score

        # food logic
        if self.head == self.food:

            self.score += 1

            reward = 10

            self._place_food()

        else:

            self.snake.pop()

        # update screen
        self._update_ui()

        self.clock.tick(SPEED)

        return reward, game_over, self.score

    # ---------------------------------
    # COLLISION
    # ---------------------------------

    def _is_collision(self, pt=None):

        if pt is None:
            pt = self.head

        # wall collision
        if pt.x > self.w - BLOCK_SIZE or pt.x < 0:
            return True

        if pt.y > self.h - BLOCK_SIZE or pt.y < 0:
            return True

        # self collision
        if pt in self.snake[1:]:
            return True

        return False

    # ---------------------------------
    # GET STATE
    # ---------------------------------

    def get_state(self):

        head = self.snake[0]

        point_l = Point(head.x - BLOCK_SIZE, head.y)
        point_r = Point(head.x + BLOCK_SIZE, head.y)
        point_u = Point(head.x, head.y - BLOCK_SIZE)
        point_d = Point(head.x, head.y + BLOCK_SIZE)

        dir_l = self.direction == Direction.LEFT
        dir_r = self.direction == Direction.RIGHT
        dir_u = self.direction == Direction.UP
        dir_d = self.direction == Direction.DOWN

        state = [

            # danger straight
            (dir_r and self._is_collision(point_r)) or
            (dir_l and self._is_collision(point_l)) or
            (dir_u and self._is_collision(point_u)) or
            (dir_d and self._is_collision(point_d)),

            # danger right
            (dir_u and self._is_collision(point_r)) or
            (dir_d and self._is_collision(point_l)) or
            (dir_l and self._is_collision(point_u)) or
            (dir_r and self._is_collision(point_d)),

            # danger left
            (dir_d and self._is_collision(point_r)) or
            (dir_u and self._is_collision(point_l)) or
            (dir_r and self._is_collision(point_u)) or
            (dir_l and self._is_collision(point_d)),

            # move direction
            dir_l,
            dir_r,
            dir_u,
            dir_d,

            # food location
            self.food.x < self.head.x,
            self.food.x > self.head.x,
            self.food.y < self.head.y,
            self.food.y > self.head.y
        ]

        return np.array(state, dtype=int)

    # ---------------------------------
    # UPDATE SCREEN
    # ---------------------------------

    def _update_ui(self):

        self.display.fill(BLACK)

        # draw snake
        for pt in self.snake:

            pygame.draw.rect(
                self.display,
                BLUE1,
                pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE)
            )

            pygame.draw.rect(
                self.display,
                BLUE2,
                pygame.Rect(pt.x + 4, pt.y + 4, 12, 12)
            )

        # draw food
        pygame.draw.rect(
            self.display,
            RED,
            pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE)
        )

        # draw score
        text = font.render("Score: " + str(self.score), True, WHITE)

        self.display.blit(text, [0, 0])

        pygame.display.flip()

    # ---------------------------------
    # MOVE
    # ---------------------------------

    def _move(self, action):

        clockwise = [
            Direction.RIGHT,
            Direction.DOWN,
            Direction.LEFT,
            Direction.UP
        ]

        idx = clockwise.index(self.direction)

        # straight
        if action == [1, 0, 0]:

            new_dir = clockwise[idx]

        # right turn
        elif action == [0, 1, 0]:

            next_idx = (idx + 1) % 4
            new_dir = clockwise[next_idx]

        # left turn
        else:

            next_idx = (idx - 1) % 4
            new_dir = clockwise[next_idx]

        self.direction = new_dir

        x = self.head.x
        y = self.head.y

        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE

        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE

        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE

        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE

        self.head = Point(x, y)


# =====================================
# MAIN
# =====================================

