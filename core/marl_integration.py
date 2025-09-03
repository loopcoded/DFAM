# core/marl_integration.py
"""
Production-grade MARL integration using a live, streaming trading environment.
- No dummy envs. The env consumes *real* price ticks pushed in from agents.
- SB3-compatible Gymnasium env with synchronous stepping.
- Reward = Δ portfolio equity - transaction_costs - slippage.
- Observation features: short/medium/long returns, volatility, RSI, EMA ratio, position.
- Actions: 0=hold, 1=long, 2=short. Position is fully switched (extend for sizing if needed).
"""
from __future__ import annotations

import time
import math
import queue
from dataclasses import dataclass
from collections import deque
from typing import Deque, Optional, Tuple
from typing import Optional
from stable_baselines3 import DQN, A2C
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
import torch.nn as nn


# -----------------------------
# Live Trading Environment
# -----------------------------

@dataclass
class EnvConfig:
    window: int = 32                  # ticks for state features
    max_steps: int = 10_000           # per-episode cap
    fee_bps: float = 2.0              # round-trip fee in basis points
    slippage_bps: float = 2.0         # assumed slippage in basis points
    drawdown_limit: float = 0.5       # episode ends at 50% drawdown
    rsi_period: int = 14


class LiveTradingEnv(gym.Env):
    """SB3-compatible trading env that blocks on a tick queue.

    Agents push ticks via `feed_tick(price, ts)`; `step()` blocks until a new
    tick arrives. Reset waits for an initial `window` worth of ticks to form
    the first observation. Portfolio is 1 unit of capital, unlevered.
    """
    metadata = {"render_modes": []}

    def __init__(self, cfg: EnvConfig | None = None):
        super().__init__()
        self.cfg = cfg or EnvConfig()
        self.tick_q: "queue.Queue[Tuple[float,float]]" = queue.Queue(maxsize=100_000)
        self.prices: Deque[float] = deque(maxlen=self.cfg.window * 4)
        self.returns: Deque[float] = deque(maxlen=self.cfg.window * 4)
        self.position: int = 0  # -1, 0, +1
        self.equity: float = 1.0
        self.high_water: float = 1.0
        self.steps: int = 0

        # Observation: [r1, r5, r10, vol_w, rsi, ema_ratio, position, sentiment_proxy]
        low = np.array([-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, -1.0, -1.0], dtype=np.float32)
        high = np.array([ 1.0,  1.0,  1.0, 5.0, 100.0, 5.0,  1.0,  1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.action_space = spaces.Discrete(3)  # 0 hold, 1 long, 2 short

    # ---- external API ----
    def feed_tick(self, price: float, ts: Optional[float] = None):
        ts = ts if ts is not None else time.time()
        self.tick_q.put((float(price), float(ts)))

    def has_window(self) -> bool:
        return len(self.prices) >= self.cfg.window

    def latest_state(self) -> Optional[np.ndarray]:
        if not self.has_window():
            return None
        return self._build_obs()

    # ---- gym API ----
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.prices.clear()
        self.returns.clear()
        self.position = 0
        self.equity = 1.0
        self.high_water = 1.0
        self.steps = 0
        # Fill initial window
        while len(self.prices) < self.cfg.window:
            price, _ = self.tick_q.get(block=True)
            self._append_price(price)
        obs = self._build_obs()
        return obs, {}

    def step(self, action: int):
        # Block until next tick
        price, _ = self.tick_q.get(block=True)
        prev_price = self.prices[-1]
        self._append_price(price)

        # Compute reward from equity delta after executing action at this tick
        prev_equity = self.equity
        # Transaction cost if position changes
        new_pos = {0: self.position, 1: 1, 2: -1}[int(action)]
        turnover = 1.0 if new_pos != self.position else 0.0
        fees = turnover * (self.cfg.fee_bps + self.cfg.slippage_bps) / 10_000.0

        # PnL from previous position over price move
        ret = (price - prev_price) / prev_price if prev_price > 0 else 0.0
        pnl = float(self.position * ret)
        self.equity *= (1.0 + pnl)
        self.equity *= (1.0 - fees)
        self.position = new_pos

        self.steps += 1
        self.high_water = max(self.high_water, self.equity)
        drawdown = 1.0 - (self.equity / self.high_water)
        terminated = self.steps >= self.cfg.max_steps or drawdown >= self.cfg.drawdown_limit
        truncated = False

        obs = self._build_obs()
        reward = float(self.equity - prev_equity)  # equity change in absolute terms
        info = {"equity": self.equity, "drawdown": drawdown, "price": price}
        return obs, reward, terminated, truncated, info

    # ---- feature engineering ----
    def _append_price(self, price: float):
        if len(self.prices) > 0:
            prev = self.prices[-1]
            self.returns.append((price - prev) / prev if prev > 0 else 0.0)
        self.prices.append(price)

    def _build_obs(self) -> np.ndarray:
        p = np.array(self.prices, dtype=np.float64)
        r = np.array(self.returns, dtype=np.float64)
        # returns over 1/5/10 ticks (last)
        def safe_ret(n):
            if len(p) < n + 1:
                return 0.0
            return float((p[-1] - p[-1 - n]) / p[-1 - n])
        r1, r5, r10 = safe_ret(1), safe_ret(5), safe_ret(10)
        # rolling volatility
        vol = float(np.std(r[-self.cfg.window:]) * math.sqrt(60)) if len(r) >= 2 else 0.0
        # RSI
        rsi = self._rsi(p[-self.cfg.window:], self.cfg.rsi_period)
        # EMA ratio
        ema = self._ema(p[-self.cfg.window:], span=max(5, self.cfg.window // 2))
        ema_ratio = float(p[-1] / ema) if ema > 0 else 1.0
        obs = np.array([r1, r5, r10, vol, rsi, ema_ratio, float(self.position), 0.0], dtype=np.float32)
        # clamp to obs space
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    @staticmethod
    def _ema(x: np.ndarray, span: int) -> float:
        if len(x) == 0:
            return 0.0
        alpha = 2 / (span + 1)
        ema = float(x[0])
        for v in x[1:]:
            ema = alpha * float(v) + (1 - alpha) * ema
        return ema

    @staticmethod
    def _rsi(x: np.ndarray, period: int) -> float:
        if len(x) < period + 1:
            return 50.0
        diffs = np.diff(x[-(period + 1):])
        gains = np.where(diffs > 0, diffs, 0.0)
        losses = np.where(diffs < 0, -diffs, 0.0)
        avg_gain = gains.mean() if gains.size else 0.0
        avg_loss = losses.mean() if losses.size else 0.0
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return float(100.0 - (100.0 / (1.0 + rs)))


# -----------------------------
# Policy wrapper
# -----------------------------
class AgentPolicy:
    """
    Lightweight streaming policy wrapper with pluggable algorithm.
    Defaults to DQN (off-policy, good for 3 discrete actions).
    Also supports A2C for a lightweight on-policy alternative.
    API remains identical to the PPO-based wrapper:
      - feed_market_tick(price, ts)
      - predict_from_latest_state() -> Optional[int]
      - learn(total_timesteps)
    """

    def __init__(self, algo: str = "DQN", learning_rate: float = 3e-4, cfg: EnvConfig | None = None):
        self.env = LiveTradingEnv(cfg)
        self.algo = algo.upper().strip()

        # Small MLP to shrink compute footprint
        policy_kwargs = dict(net_arch=[64, 64])

        if self.algo == "A2C":
            # Lightweight on-policy
            self.model = A2C(
                "MlpPolicy",
                self.env,
                learning_rate=learning_rate,
                n_steps=32,
                gamma=0.99,
                policy_kwargs=policy_kwargs,
                verbose=0,
            )
        else:
            # Default: DQN (off-policy + replay buffer)
            self.model = DQN(
                "MlpPolicy",
                self.env,
                learning_rate=learning_rate,
                buffer_size=20_000,
                learning_starts=100,
                batch_size=64,
                gamma=0.99,
                target_update_interval=500,
                train_freq=(1, "step"),
                policy_kwargs=policy_kwargs,
                verbose=0,
            )

    # --- streaming hooks ---
    def feed_market_tick(self, price: float, ts: Optional[float] = None):
        self.env.feed_tick(price, ts)

    def predict_from_latest_state(self) -> Optional[int]:
        state = self.env.latest_state()
        if state is None:
            return None
        action, _ = self.model.predict(state, deterministic=True)
        return int(action)

    # --- training ---
    def learn(self, total_timesteps: int = 5_000):
        """
        Synchronous training; step() blocks until ticks arrive.
        Keep feeding ticks during learning (MarketDataAgent streaming).
        """
        self.model.learn(total_timesteps=total_timesteps)