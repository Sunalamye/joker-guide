from .client import JokerEnvClient
from .env import JokerGymEnv, JokerGymDictEnv, EpisodeMetrics, AggregatedMetrics
from .batch_vec_env import JokerBatchVecEnv

__all__ = [
    "JokerEnvClient",
    "JokerGymEnv",
    "JokerGymDictEnv",
    "JokerBatchVecEnv",
    "EpisodeMetrics",
    "AggregatedMetrics",
]

# Optional: SB3 callbacks (requires stable_baselines3)
try:
    from .callbacks import JokerMetricsCallback, EvalMetricsCallback
    __all__.extend(["JokerMetricsCallback", "EvalMetricsCallback"])
except ImportError:
    pass  # stable_baselines3 not installed

# gymnasium.make("JokerGuide/Balatro-v0", deck="red", stake="white") — in-process engine, needs joker_core
import gymnasium as _gym

if "JokerGuide/Balatro-v0" not in _gym.registry:
    _gym.register(id="JokerGuide/Balatro-v0", entry_point="joker_env.core_env:BalatroEnv")
