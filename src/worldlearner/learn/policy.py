"""The network that chooses actions and estimates how well things will go."""

import math
from collections.abc import Mapping, Sequence
from typing import Literal, NamedTuple, cast

import torch
from torch import Tensor, nn

from worldlearner.core import Discrete, GroupSpec, Tensors

Activation = Literal["tanh", "elu"]


class Choice(NamedTuple):
    action: dict[str, Tensor]
    """As the network chose it. `ActorCritic.to_env` turns it into what the world accepts."""
    log_prob: Tensor
    value: Tensor


class ActorCritic(nn.Module):
    """Two separate networks, one for the actions and one for the value.

    Any number of leading dimensions is allowed. Continuous actions are chosen around 0 with the
    bounds at -1 and 1, whatever their units are.

    `channels` are convolutions for the observations that are boards, maps or pictures, which are
    those with 3 dimensions: layers, rows and columns. What is learned in one place then holds
    everywhere.

    With `normalize`, observations are scaled to an average of 0 and a spread of 1, as far as they
    are known by then. `notice` tells it about new ones. Grids stay as they are.
    """

    def __init__(
        self,
        group: GroupSpec,
        hidden: Sequence[int],
        channels: Sequence[int] = (),
        activation: Activation = "tanh",
        normalize: bool = False,
    ) -> None:
        super().__init__()
        self.group = group
        shapes = [field.shape for field in group.observation.values()]
        self._sizes = [
            len(part.options) if isinstance(part, Discrete) else part.size
            for part in group.action.values()
        ]
        self.outputs = sum(self._sizes)

        def network(outputs: int, scale: float) -> nn.Sequential:
            return _network(shapes, channels, hidden, outputs, scale, activation, normalize)

        self.actor, self.critic = network(self.outputs, 0.01), network(1, 1.0)
        self.spread = nn.ParameterDict(
            {
                name: nn.Parameter(torch.zeros(part.size))
                for name, part in group.action.items()
                if not isinstance(part, Discrete)
            }
        )

    def forget(self) -> None:
        """Make every option equally likely, whatever is observed."""
        nn.init.zeros_(cast("nn.Linear", self.actor[-1]).weight)
        nn.init.zeros_(cast("nn.Linear", self.actor[-1]).bias)
        for spread in self.spread.values():
            nn.init.zeros_(spread)

    @torch.no_grad()
    def notice(self, observation: Tensors) -> None:
        """Take observations into account for scaling. It changes what the networks say a little."""
        for network in (self.actor, self.critic):
            if isinstance(scale := network[0], _Scale):
                scale.notice(self.row(observation))

    def value(self, observation: Tensors) -> Tensor:
        return self.critic(self.row(observation))[..., 0]

    def act(
        self, observation: Tensors, mask: Tensors | None, random: torch.Generator | None
    ) -> Choice:
        """Choose actions. Without `random`, always the most likely one."""
        flat = self.row(observation)
        action = self.choose(self.actor(flat), mask, self.spread, random)
        log_prob, _ = self._judge(flat, mask, action)
        return Choice(action, log_prob, self.critic(flat)[..., 0])

    def choose(
        self,
        said: Tensor,
        mask: Tensors | None,
        spreads: Mapping[str, Tensor] | nn.ParameterDict,
        random: torch.Generator | None,
    ) -> dict[str, Tensor]:
        """Turn what an actor network says into actions."""
        action: dict[str, Tensor] = {}
        for name, given in self._heads(said, mask).items():
            noise = torch.empty_like(given)
            if isinstance(self.group.action[name], Discrete):
                # Adding this noise and taking the best is an exact sample, and never picks an
                # illegal option, whose score is minus infinity.
                if random is not None:
                    given = given - noise.exponential_(generator=random).clamp_min_(1e-30).log()
                action[name] = given.argmax(-1)
            elif random is None:
                action[name] = given
            else:
                action[name] = given + spreads[name].exp() * noise.normal_(generator=random)
        return action

    def judge(
        self, observation: Tensors, mask: Tensors | None, action: Tensors
    ) -> tuple[Tensor, Tensor, Tensor]:
        """The log probability of `action`, the entropy, and the value."""
        flat = self.row(observation)
        return *self._judge(flat, mask, action), self.critic(flat)[..., 0]

    def to_env(self, action: Tensors) -> dict[str, Tensor]:
        sent: dict[str, Tensor] = {}
        for name, part in self.group.action.items():
            value = action[name]
            if not isinstance(part, Discrete):
                middle, half = (part.high + part.low) / 2, (part.high - part.low) / 2
                value = (middle + half * value).clamp(part.low, part.high)
            sent[name] = value
        return sent

    def row(self, observation: Tensors) -> Tensor:
        """Everything an agent observes, one after the other."""
        parts: list[Tensor] = []
        for name, field in self.group.observation.items():
            value = observation[name]
            lead = value.shape[: value.dim() - len(field.shape)]
            parts.append(value.reshape(*lead, -1).float())
        return torch.cat(parts, -1)

    def _heads(self, given: Tensor, mask: Tensors | None) -> dict[str, Tensor]:
        """Scores of the options, or the centre of a continuous action, for each part."""
        pieces = cast("list[Tensor]", given.split(self._sizes, -1))
        heads = dict(zip(self.group.action, pieces, strict=True))
        for name, legal in (mask or {}).items():
            heads[name] = heads[name].masked_fill(~legal, -torch.inf)
        return heads

    def _judge(self, flat: Tensor, mask: Tensors | None, action: Tensors) -> tuple[Tensor, Tensor]:
        log_prob = entropy = torch.zeros((), device=flat.device)
        for name, given in self._heads(self.actor(flat), mask).items():
            if isinstance(self.group.action[name], Discrete):
                logs = given.log_softmax(-1)
                log_prob = log_prob + logs.gather(-1, action[name][..., None])[..., 0]
                possible = logs.masked_fill(logs == -torch.inf, 0)
                entropy = entropy - (logs.exp() * possible).sum(-1)
            else:
                spread = self.spread[name]
                away = (action[name] - given) / spread.exp()
                log_prob = log_prob - (away.square() / 2 + spread + _HALF_LOG_TAU).sum(-1)
                entropy = entropy + (spread + 0.5 + _HALF_LOG_TAU).sum(-1)
        return log_prob, entropy.expand_as(log_prob)


_HALF_LOG_TAU = math.log(math.tau) / 2


_UNSCALED = 0.99**2  # the scale adds 0.01 to the spread


class _Scale(nn.Module):
    """Scales every number in a row by how it has been so far, except those in grids."""

    def __init__(self, shapes: Sequence[tuple[int, ...]]) -> None:
        super().__init__()
        loose = [torch.full((math.prod(shape),), len(shape) != 3) for shape in shapes]
        self.loose = torch.cat(loose)
        self.mean = nn.Buffer(torch.zeros(len(self.loose)))
        self.square = nn.Buffer(torch.full((len(self.loose),), _UNSCALED))
        """The average squared distance from the mean."""
        self.count = nn.Buffer(torch.zeros(()))

    def notice(self, rows: Tensor) -> None:
        rows = rows.flatten(0, -2)
        if not len(rows):
            return
        loose = self.loose.to(rows.device)
        square, mean = torch.var_mean(rows, 0, correction=0)
        total = self.count + len(rows)
        part, away = len(rows) / total, mean - self.mean
        square = self.square + part * (square - self.square) + part * (1 - part) * away.square()
        self.mean.copy_((self.mean + part * away).where(loose, 0))
        self.square.copy_(square.where(loose, _UNSCALED))
        self.count.copy_(total)

    def forward(self, row: Tensor) -> Tensor:
        # Something that hardly ever changes must not become huge when it does.
        return ((row - self.mean) / (self.square.sqrt() + 0.01)).clamp(-10, 10)


class _Look(nn.Module):
    """Takes a row with everything observed, and runs convolutions over the grids in it."""

    def __init__(self, shapes: Sequence[tuple[int, ...]], channels: Sequence[int]) -> None:
        super().__init__()
        self._shapes = list(shapes)
        self._sizes = [math.prod(shape) for shape in shapes]
        self.outputs = 0
        looks: list[nn.Module] = []
        for shape, size in zip(shapes, self._sizes, strict=True):
            if len(shape) != 3:
                self.outputs += size
                continue
            layers: list[nn.Module] = []
            wide, *sides = shape
            for width in channels:
                # Large pictures get smaller with every layer.
                step = 2 if max(sides) > 16 else 1
                layer = nn.Conv2d(wide, width, 3, step, padding=1)
                nn.init.orthogonal_(layer.weight, math.sqrt(2))
                nn.init.zeros_(cast("Tensor", layer.bias))
                layers += [layer, nn.ReLU()]
                wide, sides = width, [(side + step - 1) // step for side in sides]
            looks.append(nn.Sequential(*layers))
            self.outputs += wide * math.prod(sides)
        self.looks = nn.ModuleList(looks)

    def forward(self, row: Tensor) -> Tensor:
        pieces = cast("Sequence[Tensor]", row.split(self._sizes, -1))
        parts = list(pieces)
        looks = iter(self.looks)
        for index, shape in enumerate(self._shapes):
            if len(shape) == 3:
                # Half precision makes learning from grids about a third faster on a GPU.
                with torch.autocast("cuda", torch.bfloat16, enabled=row.is_cuda):
                    seen = next(looks)(parts[index].reshape(-1, *shape))
                parts[index] = seen.float().reshape(*row.shape[:-1], -1)
        return torch.cat(parts, -1)


def _network(
    shapes: Sequence[tuple[int, ...]],
    channels: Sequence[int],
    hidden: Sequence[int],
    outputs: int,
    scale: float,
    activation: Activation,
    normalize: bool,
) -> nn.Sequential:
    layers: list[nn.Module] = [_Scale(shapes)] if normalize else []
    inputs = sum(map(math.prod, shapes))
    if channels and any(len(shape) == 3 for shape in shapes):
        look = _Look(shapes, channels)
        layers.append(look)
        inputs = look.outputs
    for width in hidden:
        bend = nn.Tanh() if activation == "tanh" else nn.ELU()
        layers += [_linear(inputs, width, math.sqrt(2)), bend]
        inputs = width
    return nn.Sequential(*layers, _linear(inputs, outputs, scale))


def _linear(inputs: int, outputs: int, scale: float) -> nn.Linear:
    layer = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(layer.weight, scale)
    nn.init.zeros_(layer.bias)
    return layer
