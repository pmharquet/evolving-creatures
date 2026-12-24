import torch

from evolving_creatures.ppo import PPO, ActorCritic, PPOConfig, gae


def test_gae_stops_at_the_end_of_an_episode():
    rewards = torch.tensor([[1.0], [1.0], [1.0]])
    values = torch.zeros(4, 1)
    dones = torch.tensor([[0.0], [1.0], [0.0]])
    advantages = gae(rewards, values, dones, gamma=0.5, lam=1.0)
    assert advantages.flatten().tolist() == [1.5, 1.0, 1.0]


def test_ppo_learns_to_copy_its_observation():
    torch.manual_seed(0)
    model = ActorCritic(obs=1, state=1, actions=1, brains=0)
    ppo = PPO(model, PPOConfig(lr=3e-3))

    def error() -> float:
        x = torch.linspace(-1, 1, 21)[:, None]
        return (model.act(x)[0] - x).abs().mean().item()

    before = error()
    for _ in range(60):
        obs = torch.rand(9, 256, 1) * 2 - 1
        with torch.no_grad():
            mean = model.act(obs[:8])[0]
            actions = mean + model.log_std.exp() * torch.randn_like(mean)
        rewards = -(actions - obs[:8]).square().squeeze(-1)
        ppo.update(obs[:8], obs, actions, rewards, torch.ones(8, 256))
    assert error() < before / 3


def test_the_first_lesson_does_not_erase_a_strong_reflex():
    def moved(config: PPOConfig) -> float:
        torch.manual_seed(0)
        model = ActorCritic(obs=5, state=5, actions=1, brains=2)
        model.actor[-1].weight.data.mul_(3000)  # orders about ten times full effort
        obs = torch.randn(9, 512, 5)
        with torch.no_grad():
            before, std = model.act(obs[:8])[0], model.log_std.exp()
            actions = before + std * torch.randn_like(before)
        rewards = -(actions - before).squeeze(-1)
        PPO(model, config).update(obs[:8], obs, actions, rewards, torch.zeros(8, 512))
        with torch.no_grad():
            return ((model.act(obs[:8])[0] - before) / std).square().mean().item() / 2

    assert moved(PPOConfig()) < 0.5
    assert moved(PPOConfig(first_lr=1e-3, stride=1e9)) > 5  # what a fixed rate does
