
import math
import pygame
from pygame import Vector2 as V
 
W, H = 900, 700
FPS = 60
SUBSTEPS = 4                # physics steps per drawn frame
DT = 1 / (FPS * SUBSTEPS)   # 1/240 s
X_C, Y_C = W // 2, H // 2
 
 
class Bone:
    """A capsule. pos is its center. At angle 0 it points straight down."""
 
    def __init__(self, half, radius, mass, pos=(0, 0), angle=0.0):
        self.half, self.radius, self.mass = half, radius, mass
        self.pos, self.angle = V(pos), angle    # angle in radians
        self.vel, self.omega = V(), 0.0         # linear and angular velocity
        length = 2 * half + 2 * radius     # full capsule length, including round ends
        width = 2 * radius
        inertia = mass * (length**2 + width**2) / 12
 
        self.inv_mass = 1 / mass if mass else 0
        self.inv_inertia = 1 / inertia if mass else 0
 
    def offset(self, local):
        """Turn a point in the bone's own frame into an offset in the world."""
        return V(local).rotate_rad(self.angle)
 
    def ends(self):
        axis = self.offset((0, self.half))
        return self.pos - axis, self.pos + axis
 
    def velocity_at(self, r):
        return self.vel + self.omega * V(-r.y, r.x)
 
    def push(self, impulse, r):
        self.vel += impulse * self.inv_mass
        self.omega += r.cross(impulse) * self.inv_inertia
 
    def draw(self, screen):
        a, b = self.ends()
        pygame.draw.line(screen, "orange", a, b, 2 * self.radius)
        pygame.draw.circle(screen, "orange", a, self.radius)
        pygame.draw.circle(screen, "orange", b, self.radius)
 
 
class Joint:
    """Pins a point on bone a to a point on bone b."""
 
    def __init__(self, a, b, at_a, at_b):
        self.a, self.b = a, b
        self.at_a, self.at_b = at_a, at_b       # points in each bone's frame
    def prepare(self):
        a, b = self.a, self.b
        self.ra, self.rb = a.offset(self.at_a), b.offset(self.at_b)
        # speed needed to close 20% of the gap in one step
        self.bias = (b.pos + self.rb - a.pos - self.ra) * (0.2 / DT)
 
        # how easily the two points move when pushed (a 2x2 matrix)
        self.k11 = self.k22 = a.inv_mass + b.inv_mass
        self.k12 = 0
        for body, r in ((a, self.ra), (b, self.rb)):
            self.k11 += body.inv_inertia * r.y * r.y
            self.k12 -= body.inv_inertia * r.x * r.y
            self.k22 += body.inv_inertia * r.x * r.x
 
    def solve(self):
        # the change in relative velocity we want
        v = -(self.b.velocity_at(self.rb) - self.a.velocity_at(self.ra) + self.bias)
        k11, k12, k22 = self.k11, self.k12, self.k22
        # solve K * p = v for the impulse p
        p = V(k22 * v.x - k12 * v.y, k11 * v.y - k12 * v.x) / (k11 * k22 - k12 * k12)
        self.a.push(-p, self.ra)
        self.b.push(p, self.rb)
def create_ragdoll():
    joints = []
 
    def attach(parent, child, at_parent, at_child):
        """Place child so the two points line up, then join them."""
        child.pos = parent.pos + parent.offset(at_parent) - child.offset(at_child)
        joints.append(Joint(parent, child, at_parent, at_child))
        return child
 
    chest = Bone(16, 30, 10, pos=(X_C, 200))          # half length, radius, mass
    head = attach(chest, Bone(6, 22, 4), (0, -42), (0, 24))
    stomach = attach(chest, Bone(10, 23, 7), (0, 26), (0, -15))
    pelvis = attach(stomach, Bone(6, 25, 7), (0, 17), (0, -12))
    bones = [chest, head, stomach, pelvis]
 
    for s in (-1, 1):                                 # left, then right
        upper = attach(chest, Bone(28, 11, 2, angle=-s * 0.3), (s * 28, -18), (0, -28))
        fore = attach(upper, Bone(28, 9, 1.5, angle=-s * 0.15), (0, 28), (0, -28))
        thigh = attach(pelvis, Bone(32, 14, 5, angle=-s * 0.08), (s * 14, 10), (0, -32))
        shin = attach(thigh, Bone(32, 11, 3.5), (0, 32), (0, -32))
        foot = attach(shin, Bone(12, 8, 1, angle=-s * math.pi / 2), (0, 34), (0, -10))
        bones += [upper, fore, thigh, shin, foot]
 
    return bones, joints
 
 
def contacts(bones):
    for b in bones:
        for end in b.ends():
            # each wall: direction away from it, and how far we're into it
            for n, depth in ((V(1, 0), b.radius - end.x),
                             (V(-1, 0), end.x + b.radius - W),
                             (V(0, 1), b.radius - end.y),
                             (V(0, -1), end.y + b.radius - H)):
                if depth > 0:
                    yield [b, end - n * b.radius - b.pos, n, depth, 0, 0]
 
 
def touch(c):
    b, r, n, depth, pn, pt = c
    t = V(-n.y, n.x)                      # direction along the wall
 
    # push out of the wall (never pull)
    k = b.inv_mass + b.inv_inertia * r.cross(n) ** 2
    bias = 0.2 / DT * max(depth - 0.5, 0)
    c[4] = max(pn + (bias - b.velocity_at(r).dot(n)) / k, 0)
    b.push(n * (c[4] - pn), r)
 
    # friction, limited by how hard the bone presses on the wall
    k = b.inv_mass + b.inv_inertia * r.cross(t) ** 2
    c[5] = max(-0.6 * c[4], min(pt - b.velocity_at(r).dot(t) / k, 0.6 * c[4]))
    b.push(t * (c[5] - pt), r)
 
 
def step(bones, joints):
    """Advance the physics by DT."""
    for bone in bones:
        bone.vel.y += 1500 * DT            # gravity
        bone.vel *= 0.999                  # a little damping
        bone.omega *= 0.995
    for joint in joints:
        joint.prepare()
    hits = list(contacts(bones))           # find wall contacts
    for _ in range(10):
        for joint in joints:
            joint.solve()
        for c in hits:
            touch(c)                       # solve wall contacts
    for bone in bones:
        bone.pos += bone.vel * DT
        bone.angle += bone.omega * DT
 
 
def draw(screen, bones):
    screen.fill("black")
    for bone in bones:
        bone.draw(screen)
 
 
def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Ragdoll")
    clock = pygame.time.Clock()
    bones, joints = create_ragdoll()
 
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        for _ in range(SUBSTEPS):
            step(bones, joints)
        draw(screen, bones)
        pygame.display.flip()
        clock.tick(FPS)
 
    pygame.quit()
 
 
if __name__ == "__main__":
    main()