"""Collecting experience, learning from it, and measuring the result."""

from .collector import Collector, Experience, Tally
from .evaluate import Played, play, watch
from .opponents import Opponents
from .players import Player, aimless, learned, scripted, seated
from .policy import ActorCritic, Choice
from .ppo import PPO, PPOConfig, advantages, make_policies, objective, policies_by_group
from .slow import Pace, Thinker, converse, thinks

__all__ = [
    "PPO",
    "ActorCritic",
    "Choice",
    "Collector",
    "Experience",
    "Opponents",
    "PPOConfig",
    "Pace",
    "Played",
    "Player",
    "Tally",
    "Thinker",
    "advantages",
    "aimless",
    "converse",
    "learned",
    "make_policies",
    "objective",
    "play",
    "policies_by_group",
    "scripted",
    "seated",
    "thinks",
    "watch",
]
