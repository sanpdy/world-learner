import dataclasses
import math
from collections.abc import Mapping

import pytest
import torch
from small_worlds import Ledge, Quiz
from torch import Tensor
from torch.func import functional_call, vmap

from worldlearner.core import (
    BadConfig,
    Continuous,
    Discrete,
    Field,
    GroupSpec,
    Ready,
    Step,
    Tensors,
    build,
    check_dense,
    make,
    seeds,
)
from worldlearner.core.spec import places
from worldlearner.learn import PPO, ActorCritic, Experience, PPOConfig, advantages, play

FAST = PPOConfig(ticks=16, epochs=4, batches=2, rate=3e-3, hidden=(32,))


def random_experience(ticks: int, agents: int) -> Experience:
    shape = (ticks, agents, 1)
    ending = torch.rand(shape)
    return Experience(
        observation={},
        successor={},
        mask={},
        action={},
        log_prob=torch.zeros(shape),
        value=torch.randn(shape, dtype=torch.float64),
        reward=torch.randn(shape, dtype=torch.float64),
        acted=(torch.rand(shape) < 0.6) & ~(ending > 0.95),
        terminated=ending < 0.08,
        truncated=(ending > 0.04) & (ending < 0.15),  # some have both endings
        failed=ending > 0.95,
        last_value=torch.randn(shape[1:], dtype=torch.float64),
    )


def test_advantages_match_the_definition_followed_one_decision_at_a_time() -> None:
    torch.manual_seed(0)
    e, after = random_experience(40, 50), torch.randn(40, 50, 1, dtype=torch.float64)
    discount, smoothing = 0.9, 0.7
    result = advantages(e, after, discount, smoothing)

    def by_hand(start: int, agent: int) -> float:
        """Walk forward from a decision to the next one, adding up what is earned on the way."""
        at = (agent, 0)
        total, weight, t = 0.0, 1.0, start
        while True:
            total += weight * float(e.reward[t][at])
            weight *= discount
            if e.terminated[t][at]:
                future, ahead = 0.0, 0.0
            elif e.truncated[t][at]:
                future, ahead = float(after[t][at]), 0.0
            elif t + 1 == len(e.value):
                future, ahead = float(e.last_value[at]), 0.0
            elif e.failed[t + 1][at]:
                future, ahead = float(e.value[t + 1][at]), 0.0
            elif e.acted[t + 1][at]:
                future, ahead = float(e.value[t + 1][at]), by_hand(t + 1, agent)
            else:
                t += 1
                continue
            return total + weight * (future + smoothing * ahead) - float(e.value[start][at])

    checked = 0
    for tick, agent, _ in places(e.acted):
        assert math.isclose(float(result[tick, agent, 0]), by_hand(tick, agent), abs_tol=1e-9)
        checked += 1
    assert checked > 1000


MIXED = GroupSpec(
    1,
    {"a": Field((2,)), "b": Field((), torch.int64)},
    {"pick": Discrete(("x", "y", "z")), "push": Continuous(2, low=0.0, high=10.0)},
)


def test_actions_are_drawn_with_the_probability_that_is_reported() -> None:
    torch.manual_seed(1)
    policy = ActorCritic(MIXED, (8,))
    with torch.no_grad():
        policy.actor[-1].bias += torch.tensor([1.0, 0.0, 5.0, 0.2, -0.3])  # type: ignore[operator]
        policy.spread["push"] += torch.tensor([0.5, -0.2])
    count = 40_000
    seen = {"a": torch.ones(count, 2), "b": torch.full((count,), 3)}
    mask = {"pick": torch.tensor([True, True, False]).expand(count, 3)}
    choice = policy.act(seen, mask, torch.Generator().manual_seed(2))
    picked, pushed = choice.action["pick"], choice.action["push"]
    assert not (picked == 2).any()  # the best option, but it is not allowed

    log_prob, entropy, value = policy.judge(seen, mask, choice.action)
    assert torch.allclose(log_prob, choice.log_prob)
    assert torch.allclose(value, choice.value)
    # With the other parts integrated out, what was drawn must agree with what is claimed.
    assert abs(float((-log_prob.mean() - entropy[0]).detach())) < 0.03
    normal = torch.distributions.Normal(pushed.mean(0), pushed.std(0))
    share = (picked == 0).float().mean()
    by_hand = normal.log_prob(pushed).sum(-1) + torch.where(picked == 0, share, 1 - share).log()
    assert abs(float((by_hand - log_prob).mean().detach())) < 0.01

    sent = policy.to_env({"pick": picked, "push": torch.tensor([[0.0, 1.0], [-9.0, 0.5]])})
    assert sent["push"].tolist() == [[5.0, 10.0], [0.0, 7.5]]


def test_convolutions_see_the_same_thing_everywhere() -> None:
    group = GroupSpec(
        1, {"me": Field((2,)), "map": Field((3, 9, 9))}, {"go": Discrete(("left", "right"))}
    )
    policy = ActorCritic(group, (16,), (4, 8))
    look = policy.actor[0]
    board = torch.zeros(5, 2, 3, 9, 9)
    board[..., 1, 3, 3] = 1
    row = policy.row({"me": torch.full((5, 2, 2), 7.0), "map": board})
    seen = look(row)
    assert seen.shape == (5, 2, 2 + 8 * 9 * 9)
    assert (seen[..., :2] == 7).all()  # what is not a grid stays as it is
    moved = look(policy.row({"me": torch.zeros(5, 2, 2), "map": board.roll((2, 1), (-2, -1))}))
    here, there = (v[..., 2:].view(5, 2, 8, 9, 9) for v in (seen, moved))
    assert here.abs().sum() > 0
    assert torch.allclose(here.roll((2, 1), (-2, -1)), there, atol=1e-6)
    # Several versions can look at once, as opponents do.
    other = ActorCritic(group, (16,), (4, 8))
    both = [dict(p.actor.named_parameters()) for p in (policy, other)]
    stacked = {k: torch.stack([v[k] for v in both]) for k in both[0]}

    def one(parameters: dict[str, Tensor], seen: Tensor) -> Tensor:
        return functional_call(policy.actor, parameters, (seen,))

    at_once = vmap(one, (0, None))(stacked, row)
    assert torch.allclose(at_once, torch.stack([policy.actor(row), other.actor(row)]), atol=1e-5)
    # Without them the network is the same as before, so that old Checkpoints still fit.
    assert set(ActorCritic(group, (16,)).state_dict()) == {
        f"{net}.{layer}.{part}"
        for net in ("actor", "critic")
        for layer in (0, 2)
        for part in ("weight", "bias")
    }


def test_observations_are_scaled_by_how_they_have_been() -> None:
    group = GroupSpec(
        1, {"map": Field((2, 3, 3)), "me": Field((4,))}, {"go": Discrete(("left", "right"))}
    )
    policy = ActorCritic(group, (16,), normalize=True)
    dice = torch.Generator().manual_seed(0)
    me = torch.randn(3000, 1, 4, generator=dice) * torch.tensor([1.0, 100.0, 0.01, 0.0])
    me = me + torch.tensor([0.0, 500.0, 3.0, 7.0])
    board = torch.rand(3000, 1, 2, 3, 3, generator=dice)
    seen = {"map": board, "me": me}
    for start, end in ((0, 1), (1, 1000), (1000, 3000)):  # it does not matter how they arrive
        policy.notice({k: v[start:end] for k, v in seen.items()})
    for network in (policy.actor, policy.critic):
        scaled = network[0](policy.row(seen))
        assert torch.allclose(scaled[..., :18], board.flatten(2))  # boards stay as they are
        told = scaled[..., 18:].flatten(0, 1)
        assert torch.allclose(told.mean(0), torch.zeros(4), atol=1e-3)
        expected = me.flatten(0, 1).std(0, correction=0)
        assert torch.allclose(told.std(0, correction=0), expected / (expected + 0.01), atol=1e-3)
    other = ActorCritic(group, (16,), normalize=True)
    other.load_state_dict(policy.state_dict())  # it is part of what a Checkpoint holds
    assert torch.equal(other.actor(policy.row(seen)), policy.actor(policy.row(seen)))


def test_a_restored_learner_still_changes_its_learning_rate() -> None:
    def moved(goal: float, step: int) -> float:
        """How far one update moves the policy of a restored learner."""
        config = PPOConfig(ticks=16, epochs=8, policy_change=goal, rate=1e-3)
        learner = PPO(Ledge(8), config, steps=100_000, seed=0)
        learner.advance()
        policy, resume, state = learner.saved()
        again = PPO(Ledge(8), config, steps=100_000, seed=0)
        again.restore(policy, resume, state | {"rates": {}, "step": step})
        before = {k: v.clone() for k, v in again.saved()[0].items()}
        again.advance()
        return sum(float((v - before[k]).abs().sum()) for k, v in again.saved()[0].items())

    assert moved(0.0, step=99_000) < moved(0.0, step=0) / 5  # it falls towards the end
    assert moved(1e-9, step=0) < moved(10.0, step=0) / 5  # it adapts


def test_the_learning_rate_follows_how_much_the_policy_changes() -> None:
    def rate(goal: float) -> float:
        config = PPOConfig(ticks=16, epochs=4, policy_change=goal, rate=1e-3)
        learner = PPO(Ledge(8), config, steps=10_000, seed=0)
        for _ in range(3):
            learner.advance()
        again = PPO(Ledge(8), config, steps=10_000, seed=0)
        again.restore(*learner.saved())
        assert again.saved()[2] == learner.saved()[2]
        return learner.saved()[2]["rates"]["walker"]

    assert rate(1e-9) == pytest.approx(1e-5)  # any change is too much
    assert rate(10.0) == pytest.approx(1e-2)  # and here none is enough


def test_large_pictures_get_smaller() -> None:
    group = GroupSpec(1, {"eye": Field((3, 64, 48))}, {"go": Discrete(("left", "right"))})
    policy = ActorCritic(group, (16,), (8, 8, 8))
    assert policy.actor[0](torch.zeros(2, 3 * 64 * 48)).shape == (2, 8 * 16 * 12)


def test_without_random_numbers_the_most_likely_action_is_taken() -> None:
    policy = ActorCritic(MIXED, (8,))
    seen = {"a": torch.randn(5, 2), "b": torch.arange(5)}
    best = policy.act(seen, None, None)
    other = policy.act(seen, None, torch.Generator().manual_seed(0))
    assert (best.log_prob >= other.log_prob).all()
    assert torch.equal(best.action["push"], policy.act(seen, None, None).action["push"])


def test_ppo_finds_the_best_answers_when_the_reward_comes_while_waiting() -> None:
    assert not check_dense(Quiz).problems
    learner = PPO(Quiz(16), FAST, steps=15_000, seed=0)

    def score() -> float:
        policies = {k: p for k, p in learner.policies.items() if isinstance(p, ActorCritic)}
        returns = play(Quiz(200), policies, seeds(9, "test", 200)).returns["pupil"]
        return sum(returns) / len(returns)

    assert score() < 3.5
    while learner.step < 15_000:
        learner.advance()
    assert score() == Quiz.BEST


def test_an_unchanged_policy_gives_its_actions_the_same_probability_in_the_update() -> None:
    once = dataclasses.replace(FAST, epochs=1, batches=1)
    report = PPO(Quiz(8), once, steps=1000, seed=0).advance()
    assert abs(report["pupil/policy_change"]) < 1e-6
    assert report["pupil/clipped"] == 0


def test_every_attempt_meets_new_worlds() -> None:
    met: list[Tensor] = []

    class Noted(Ledge):
        def reset(self, seeds: Tensor) -> Mapping[str, Ready]:
            met.append(seeds.clone())
            return super().reset(seeds)

    for attempt in (1, 2, 1):
        PPO(Noted(4), FAST, steps=1, seed=0, attempt=attempt)
    assert not torch.equal(met[0], met[1])
    assert torch.equal(met[0], met[2])


def test_reward_weights_change_what_is_learned_but_not_what_is_reported() -> None:
    plain = PPO(Ledge(16), FAST, steps=100_000, seed=0)
    careless = PPO(Ledge(16), FAST, steps=100_000, seed=0, reward_weights={"fell": -1.0})
    first, second = plain.advance(), careless.advance()
    assert first["walker/return"] == second["walker/return"]
    assert first["walker/value_loss"] != second["walker/value_loss"]
    with pytest.raises(ValueError, match="no reward terms"):
        PPO(Ledge(1), FAST, steps=1, seed=0, reward_weights={"typo": 1.0})


def test_training_continues_exactly_from_what_was_saved() -> None:
    learner = PPO(Ledge(8), FAST, steps=10_000, seed=0)
    for _ in range(3):
        learner.advance()
    policy, resume, state = learner.saved()
    policy, resume = ({k: v.clone() for k, v in part.items()} for part in (policy, resume))
    other = PPO(Ledge(8), FAST, steps=10_000, seed=0, attempt=2)
    other.restore(policy, resume, state)
    for ours, theirs in zip(other.saved()[:2], (policy, resume), strict=True):
        assert ours.keys() == theirs.keys()
        assert all(torch.equal(ours[name], theirs[name]) for name in ours)
    assert other.step == learner.step


def test_the_same_seed_learns_the_same_and_another_does_not() -> None:
    def weights(seed: int) -> Tensor:
        learner = PPO(Ledge(8), FAST, steps=10_000, seed=seed)
        learner.advance()
        return torch.cat([p.detach().flatten() for p in learner.policies.parameters()])

    assert torch.equal(weights(3), weights(3))
    assert not torch.equal(weights(3), weights(4))


class Breaks(Ledge):
    """World 0 fails at every fifth tick, and its reward is then not a number."""

    count = 0

    def step(self, actions: Mapping[str, Tensors]) -> Step:
        step = super().step(actions)
        self.count += 1
        if self.count % 5:
            return step
        out = step.outcome["walker"]
        bad = torch.zeros_like(out.reward, dtype=torch.bool)
        bad[0] = True
        nan = out.reward.masked_fill(bad, math.nan)
        out = out._replace(reward=nan, reward_terms=nan[..., None].expand(-1, -1, 2))
        return step._replace(outcome={"walker": out}, world_error=bad[:, 0].long())


def test_a_failed_world_does_not_reach_the_policy() -> None:
    learner = PPO(Breaks(4), FAST, steps=10_000, seed=0)
    report = learner.advance()
    assert report["failed_worlds"] == 3
    assert learner.step == 16 * 4 * 2 - 3 * 2
    assert all(math.isfinite(value) for value in report.values())
    assert all(p.isfinite().all() for p in learner.policies.parameters())


def test_every_world_plays_one_episode() -> None:
    learner = PPO(Ledge(1), FAST, steps=1, seed=0)
    policies = {k: p for k, p in learner.policies.items() if isinstance(p, ActorCritic)}
    played = play(Ledge(50), policies, seeds(0, "x", 50))
    # Two walkers are there when a world ends, and others may have fallen before.
    assert len(played.returns["walker"]) >= 100
    assert max(played.lengths["walker"]) <= Ledge.LIMIT
    assert played.unfinished_worlds == played.failed_worlds == 0
    assert play(Ledge(50), policies, seeds(0, "x", 50)) == played
    assert play(Breaks(4), policies, seeds(0, "x", 4)).failed_worlds == 1
    assert play(Ledge(4), policies, seeds(0, "x", 4), limit=1).unfinished_worlds == 4


def test_seeds_do_not_depend_on_how_many_there_are() -> None:
    assert torch.equal(seeds(1, "a", 3), seeds(1, "a", 10)[:3])
    assert not torch.equal(seeds(1, "a", 3), seeds(1, "b", 3))
    assert not torch.equal(seeds(1, "a", 3), seeds(1, "a", 3, attempt=1))


@dataclasses.dataclass(frozen=True)
class Outer:
    ppo: PPOConfig
    count: int
    device: str | None = None
    weights: dict[str, float] = dataclasses.field(default_factory=dict[str, float])


def test_settings_are_converted_and_checked() -> None:
    made = build(Outer, {"ppo": {"hidden": [8, 8], "rate": 1}, "count": 2, "weights": {"a": 1}})
    assert made.ppo.hidden == (8, 8)
    assert isinstance(made.ppo.rate, float)
    assert build(Outer, dataclasses.asdict(made)) == made


@pytest.mark.parametrize(
    ("values", "complaint"),
    [
        ({"ppo": {}}, "count is missing"),
        ({"ppo": {"rte": 1}, "count": 1}, "no setting ppo.rte"),
        ({"ppo": {"rate": "fast"}, "count": 1}, "ppo.rate must be float"),
        ({"ppo": {"hidden": [1, "x"]}, "count": 1}, r"ppo.hidden\[1\] must be int"),
        ({"ppo": {}, "count": True}, "count must be int"),
        ({"ppo": {"clip": 0}, "count": 1}, "ppo: rate and clip"),
        ({"ppo": {"activation": "relu"}, "count": 1}, "ppo.activation must be 'tanh' or 'elu'"),
        ({"ppo": 3, "count": 1}, "ppo must be an object"),
        ({"ppo": {}, "count": 1, "device": 0}, "device must be str"),
    ],
)
def test_bad_settings_are_named(values: object, complaint: str) -> None:
    with pytest.raises(BadConfig, match=complaint):
        build(Outer, values)


@pytest.mark.parametrize("name", ["os:system", "no.such.module:x", "nonsense", "small_worlds:Camp"])
def test_only_marked_environments_can_be_named(name: str) -> None:
    with pytest.raises(LookupError):
        make(name, 1, {})


def test_a_reward_that_is_no_number_stops_the_training() -> None:
    env = Ledge(4)
    step = env.step

    def broken(actions: Mapping[str, Tensors]) -> Step:
        done = step(actions)
        out = done.outcome["walker"]
        terms = out.reward_terms.clone()
        terms[0, 0, 0] = float("nan")
        return done._replace(outcome={"walker": out._replace(reward_terms=terms)})

    env.step = broken  # pyright: ignore[reportAttributeAccessIssue]
    learner = PPO(env, PPOConfig(ticks=8, hidden=(8,)), steps=1000, seed=0)
    with pytest.raises(ValueError, match="walker: a reward was not a finite number"):
        learner.advance()
