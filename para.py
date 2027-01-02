from train import Policy, TORQUES, state, reset

n_in = len(state(reset()[0]))
policy = Policy(n_in, len(TORQUES))

print("inputs:", n_in)
print("parameters:", sum(p.numel() for p in policy.parameters()))