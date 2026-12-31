import math
import pygame
from pygame import Vector2 as V

W, H, DT = 900, 700, 1 / 240

class Bone:
    """A capsule. At angle 0 it points straight down."""
    def __init__(self, half, radius, mass, angle=0.0, pos=(0, 0)):
        self.pos, self.vel, self.angle, self.omega = V(pos), V(), angle, 0.0
        self.half, self.radius = half, radius
        self.inv_mass = 1 / mass if mass else 0   # mass 0 = immovable
        inertia = mass * ((2 * half + 2 * radius) ** 2 + (2 * radius) ** 2) / 12
        self.inv_inertia = 1 / inertia if mass else 0

    def offset(self, local):
        return V(local).rotate_rad(self.angle)

    def ends(self):
        axis = self.offset((0, self.half))
        return self.pos - axis, self.pos + axis

    def velocity_at(self, r):
        return self.vel + self.omega * V(-r.y, r.x)

    def push(self, impulse, r):
        self.vel += impulse * self.inv_mass
        self.omega += r.cross(impulse) * self.inv_inertia

class Joint:
    def __init__(self, a, b, at_a, at_b):
        self.a, self.b, self.at_a, self.at_b = a, b, at_a, at_b

    def prepare(self):
        a, b = self.a, self.b
        self.ra, self.rb = a.offset(self.at_a), b.offset(self.at_b)
        self.bias = (b.pos + self.rb - a.pos - self.ra) * (0.2 / DT)
        self.k11 = self.k22 = a.inv_mass + b.inv_mass
        self.k12 = 0
        for body, r in ((a, self.ra), (b, self.rb)):
            self.k11 += body.inv_inertia * r.y * r.y
            self.k12 -= body.inv_inertia * r.x * r.y
            self.k22 += body.inv_inertia * r.x * r.x

    def solve(self):
        v = -(self.b.velocity_at(self.rb) - self.a.velocity_at(self.ra) + self.bias)
        k11, k12, k22 = self.k11, self.k12, self.k22
        p = V(k22 * v.x - k12 * v.y, k11 * v.y - k12 * v.x) / (k11 * k22 - k12 * k12)
        self.a.push(-p, self.ra)
        self.b.push(p, self.rb)

def contacts(bones):
    for b in bones:
        for end in b.ends():
            for n, depth in ((V(1, 0), b.radius - end.x), (V(-1, 0), end.x + b.radius - W),
                             (V(0, 1), b.radius - end.y), (V(0, -1), end.y + b.radius - H)):
                if depth > 0:
                    yield [b, end - n * b.radius - b.pos, n, depth, 0, 0]

def touch(c):
    """Push out of the wall, then apply friction. c stores the running totals."""
    b, r, n, depth, pn, pt = c
    t = V(-n.y, n.x)
    k = b.inv_mass + b.inv_inertia * r.cross(n) ** 2
    bias = 0.2 / DT * max(depth - 0.5, 0)
    c[4] = max(pn + (bias - b.velocity_at(r).dot(n)) / k, 0)
    b.push(n * (c[4] - pn), r)
    k = b.inv_mass + b.inv_inertia * r.cross(t) ** 2
    c[5] = max(-0.6 * c[4], min(pt - b.velocity_at(r).dot(t) / k, 0.6 * c[4]))
    b.push(t * (c[5] - pt), r)

def create_ragdoll():
    joints = []
    def attach(parent, child, at_parent, at_child):
        child.pos = parent.pos + parent.offset(at_parent) - child.offset(at_child)
        joints.append(Joint(parent, child, at_parent, at_child))
        return child

    chest = Bone(16, 30, 10, pos=(W / 2, 200))       # half length, radius, mass
    head = attach(chest, Bone(6, 22, 4), (0, -42), (0, 24))
    stomach = attach(chest, Bone(10, 23, 7), (0, 26), (0, -15))
    pelvis = attach(stomach, Bone(6, 25, 7), (0, 17), (0, -12))
    bones = [chest, head, stomach, pelvis]
    for s in (-1, 1):                                # left, right
        upper = attach(chest, Bone(28, 11, 2, -s * 0.3), (s * 28, -18), (0, -28))
        fore = attach(upper, Bone(28, 9, 1.5, -s * 0.15), (0, 28), (0, -28))
        thigh = attach(pelvis, Bone(32, 14, 5, -s * 0.08), (s * 14, 10), (0, -32))
        shin = attach(thigh, Bone(32, 11, 3.5), (0, 32), (0, -32))
        foot = attach(shin, Bone(12, 8, 1, -s * math.pi / 2), (0, 34), (0, -10))
        bones += [upper, fore, thigh, shin, foot]
    return bones, joints

def step(bones, joints):
    for b in bones:
        b.vel = (b.vel + V(0, 1500 * DT)) * 0.999
        b.omega *= 0.995
    for j in joints:
        j.prepare()
    hits = list(contacts(bones))
    for _ in range(10):
        for j in joints:
            j.solve()
        for c in hits:
            touch(c)
    for b in bones:
        b.pos += b.vel * DT
        b.angle += b.omega * DT

def grab(bones, point):
    """Return a joint pinning the bone under the mouse to an immovable point."""
    for b in reversed(bones):
        a, z = b.ends()
        t = max(0, min((point - a).dot(z - a) / (z - a).length_squared(), 1))
        if point.distance_to(a.lerp(z, t)) <= b.radius:
            local = (point - b.pos).rotate_rad(-b.angle)
            return Joint(Bone(0, 0, 0, pos=point), b, (0, 0), local)

def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    clock = pygame.time.Clock()
    bones, joints = create_ragdoll()
    drag = None
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return
            if e.type == pygame.MOUSEBUTTONDOWN:
                drag = grab(bones, V(e.pos))
            if e.type == pygame.MOUSEBUTTONUP:
                drag = None
        if drag:
            drag.a.pos = V(pygame.mouse.get_pos())
        for _ in range(4):
            step(bones, joints + [drag] if drag else joints)
        screen.fill("white")
        for b in bones:
            a, z = b.ends()
            pygame.draw.line(screen, "steelblue", a, z, 2 * b.radius)
            pygame.draw.circle(screen, "steelblue", a, b.radius)
            pygame.draw.circle(screen, "steelblue", z, b.radius)
        pygame.display.flip()
        clock.tick(60)

if __name__ == "__main__":
    main()