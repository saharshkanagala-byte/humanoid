"""Train the ragdoll in main.py to stand.

python train.py          train (Ctrl+C to stop; progress is saved)
python train.py watch    watch the saved policy
"""
import sys

import torch
from torch import nn

import mainv2 as sim

TRAIN_STEPS = 100_000    # one training step = one episode
EPISODE = 180            # actions per episode (3 seconds)
GAMMA = 0.97             # how much later rewards count
SAVE = "policy.pt"

# max motor torque for each joint, in the order create_ragdoll makes them
LIMB = [4e5, 2e5, 3e6, 2e6, 8e5]            # shoulder, elbow, hip, knee, ankle
TORQUES = [3e5, 3e6, 3e6] + LIMB + LIMB     # neck, two spine joints, both sides


def reset():
    """A new ragdoll, feet on the floor, with a slight random lean."""
    bones, joints = sim.create_ragdoll()
    lowest = max(max(end.y for end in b.ends()) + b.radius for b in bones)
    lean = (torch.rand(1).item() - 0.5) * 100
    for b in bones:
        b.pos.y += sim.H - lowest
        b.vel.x = lean
    return bones, joints


def state(bones):
    pelvis = bones[3]
    values = [(sim.H - pelvis.pos.y) / 100]
    for b in bones:
        rel = (b.pos - pelvis.pos) / 100
        values += [rel.x, rel.y,
                   sim.math.sin(b.angle), sim.math.cos(b.angle),
                   b.vel.x / 500, b.vel.y / 500, b.omega / 10]
    return torch.tensor(values, dtype=torch.float32)


def reward(bones):
    head, pelvis = bones[1], bones[3]
    height = (sim.H - head.pos.y) / 250        # about 1 when standing
    flat_hip = sim.math.cos(pelvis.angle)      # 1 when the hip is level
    return height + 0.5 * flat_hip


def act(bones, joints, action):
    """Each motor aims for a joint speed, limited by its maximum torque."""
    for _ in range(sim.SUBSTEPS):
        for j, a, limit in zip(joints, action, TORQUES):
            target = 6 * max(-1.0, min(a, 1.0))            # radians per second
            error = target - (j.b.omega - j.a.omega)
            impulse = error / (j.a.inv_inertia + j.b.inv_inertia)
            impulse = max(-limit * sim.DT, min(impulse, limit * sim.DT))
            j.a.omega -= impulse * j.a.inv_inertia
            j.b.omega += impulse * j.b.inv_inertia
        sim.step(bones, joints)


class Policy(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(n_in, 128), nn.Tanh(),
                                   nn.Linear(128, 128), nn.Tanh(),
                                   nn.Linear(128, n_out))
        self.critic = nn.Sequential(nn.Linear(n_in, 128), nn.Tanh(),
                                    nn.Linear(128, 1))
        self.log_std = nn.Parameter(torch.full((n_out,), -0.7))

    def forward(self, s):
        """Return the action distribution and the expected return."""
        dist = torch.distributions.Normal(self.actor(s), self.log_std.exp())
        return dist, self.critic(s).squeeze(-1)


def run_episode(policy, screen, step_number):
    bones, joints = reset()
    states, actions, rewards = [], [], []
    for _ in range(EPISODE):
        s = state(bones)
        with torch.no_grad():
            action = policy(s)[0].sample()
        act(bones, joints, action.tolist())
        states.append(s)
        actions.append(action)
        rewards.append(reward(bones))

        # show the ragdoll after every action
        for event in sim.pygame.event.get():
            if event.type == sim.pygame.QUIT:
                raise KeyboardInterrupt
        sim.draw(screen, bones)
        sim.pygame.display.set_caption(f"Training step {step_number}")
        sim.pygame.display.flip()
        sim.pygame.time.wait(12)
    return torch.stack(states), torch.stack(actions), rewards


def train():
    policy = Policy(len(state(reset()[0])), len(TORQUES))
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    sim.pygame.init()
    screen = sim.pygame.display.set_mode((sim.W, sim.H))
    for i in range(1, TRAIN_STEPS + 1):
        states, actions, rewards = run_episode(policy, screen, i)

        returns, total = [], 0.0
        for r in reversed(rewards):
            total = r + GAMMA * total
            returns.append(total)
        returns = torch.tensor(returns[::-1])

        dist, value = policy(states)
        advantage = returns - value.detach()
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        log_prob = dist.log_prob(actions).sum(-1)
        actor_loss = -(log_prob * advantage).mean()    # favor better actions
        critic_loss = (value - returns).pow(2).mean()

        optimizer.zero_grad()
        (actor_loss + 0.01 * critic_loss).backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

        print(f"step {i}  reward {sum(rewards) / len(rewards):.3f}", flush=True)
        if i % 50 == 0:
            torch.save(policy.state_dict(), SAVE)


def watch():
    pygame = sim.pygame
    policy = Policy(len(state(reset()[0])), len(TORQUES))
    policy.load_state_dict(torch.load(SAVE))
    pygame.init()
    screen = pygame.display.set_mode((sim.W, sim.H))
    clock = pygame.time.Clock()
    bones, joints = reset()
    frame = 0
    while True:
        if any(e.type == pygame.QUIT for e in pygame.event.get()):
            return
        with torch.no_grad():
            act(bones, joints, policy(state(bones))[0].mean.tolist())
        sim.draw(screen, bones)
        pygame.display.flip()
        clock.tick(sim.FPS)
        frame += 1
        if frame % EPISODE == 0:
            bones, joints = reset()


if __name__ == "__main__":
    watch() if "watch" in sys.argv else train()