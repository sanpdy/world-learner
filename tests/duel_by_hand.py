"""The rules of the duel once more, for one fight and with plain numbers.

It was written from the description of the rules and not from the tensors, so that a mistake would
have to be made twice to go unnoticed.
"""

from dataclasses import dataclass

IDLE, JAB, HEAVY, SWEEP, THROW, GUARD, STUNNED, DOWN = range(8)
BACK, STAY, FORWARD, JUMP = range(4)
EDGE, WIDTH, HEIGHT = 5000, 700, 1500

BEFORE = {JAB: 4, HEAVY: 13, SWEEP: 8, THROW: 5}
ACTIVE = {JAB: 2, HEAVY: 3, SWEEP: 3, THROW: 2}
AFTER = {JAB: 7, HEAVY: 20, SWEEP: 19, THROW: 22}
REACH = {JAB: 1150, HEAVY: 1500, SWEEP: 1350, THROW: 950}
ABOVE = {JAB: 700, HEAVY: 1200, SWEEP: 250, THROW: 250}
DAMAGE = {JAB: 6, HEAVY: 18, SWEEP: 9, THROW: 13}
STUN = {JAB: 9, HEAVY: 16, SWEEP: 30, THROW: 34}
PUSH = {JAB: 70, HEAVY: 150, SWEEP: 60, THROW: 130}
TIRES = {JAB: 9, HEAVY: 26, SWEEP: 20, THROW: 20}


@dataclass
class Fighter:
    x: int
    face: int
    z: int = 0
    drift: int = 0
    slide: int = 0
    rise: int = 0
    doing: int = IDLE
    since: int = 0
    """Ticks since an attack began."""
    stuck: int = 0
    """Ticks for which it stays stunned or on the floor."""
    landed: bool = False
    health: int = 100
    stamina: int = 100

    @property
    def left(self) -> int:
        if self.doing in BEFORE:
            return BEFORE[self.doing] + ACTIVE[self.doing] + AFTER[self.doing] - self.since
        return self.stuck


@dataclass
class Fight:
    fighters: list[Fighter]
    time: int = 900
    winner: int | None = None
    """-1 for a draw."""

    def tick(self, actions: list[tuple[int, int]]) -> None:
        a, b = self.fighters
        # Both begin at the same time, so neither sees where the other one goes.
        at_a, at_b = a.x, b.x
        self._begin(a, at_b, *actions[0])
        self._begin(b, at_a, *actions[1])
        self._keep_apart()
        blows = [(me, you) for me, you in ((a, b), (b, a)) if self._hits(me, you)]
        for me, _ in blows:
            me.landed = True
        clash = len(blows) == 2 and a.doing == b.doing
        if clash:
            blows = []
        # Everything is decided before anything changes, because both can hit at once.
        effects = [
            (you, me.doing, me.face, self._guards(you, me) and me.doing != THROW)
            for me, you in blows
        ]
        for f in self.fighters:
            if f.doing in BEFORE:
                f.since += 1
                if f.left == 0:
                    f.doing = IDLE
            elif f.doing in (STUNNED, DOWN):
                f.stuck -= 1
                if f.stuck == 0:
                    f.doing = IDLE
        for victim, attack, way, guarded in effects:
            self._suffer(victim, attack, way, guarded)
        if clash:
            a.slide, b.slide = -170 * a.face, -170 * b.face
        for f in self.fighters:
            if f.doing in (IDLE, DOWN):
                f.stamina += 1
            f.stamina = min(100, max(0, f.stamina))
        self.time -= 1
        if a.health == 0 or b.health == 0 or self.time == 0:
            self.winner = -1 if a.health == b.health else int(b.health > a.health)

    def _begin(self, me: Fighter, opponent: int, feet: int, hands: int) -> None:
        ground = me.z == 0
        if me.doing in (IDLE, GUARD):
            if ground and me.x != opponent:
                me.face = 1 if opponent > me.x else -1
            me.doing, me.since, me.landed = hands, 0, False
            if hands in BEFORE:
                me.stamina -= TIRES[hands]
        walk = 0
        if ground:
            me.drift = 0
        if ground and me.doing == IDLE:
            if feet == JUMP:
                me.drift, me.rise = 105 * me.face, 215
            else:
                walk = {BACK: -80, STAY: 0, FORWARD: 105}[feet] * me.face
        lunge = 35 * me.face if me.doing == HEAVY and me.since < BEFORE[HEAVY] else 0
        me.x += walk + me.drift + lunge + me.slide
        if me.slide:
            size = max(0, abs(me.slide) - 12)
            me.slide = size if me.slide > 0 else -size
        me.z = max(0, me.z + me.rise)
        me.rise = me.rise - 21 if me.z else 0

    def _keep_apart(self) -> None:
        a, b = self.fighters
        for f in self.fighters:
            f.x = min(EDGE, max(-EDGE, f.x))
        if abs(a.x - b.x) >= WIDTH or abs(a.z - b.z) >= HEIGHT:
            return
        left, right = (a, b) if a.x <= b.x else (b, a)
        push = (WIDTH - (right.x - left.x) + 1) // 2
        left.x, right.x = left.x - push, right.x + push
        if left.x < -EDGE:
            left.x = -EDGE
            right.x = max(right.x, left.x + WIDTH)
        if right.x > EDGE:
            right.x = EDGE
            left.x = min(left.x, right.x - WIDTH)

    def _hits(self, me: Fighter, you: Fighter) -> bool:
        if me.doing not in BEFORE or me.landed or you.doing == DOWN or you.health == 0:
            return False
        begin = BEFORE[me.doing]
        ahead = (you.x - me.x) * me.face
        return (
            begin <= me.since < begin + ACTIVE[me.doing]
            and -WIDTH // 2 <= ahead <= REACH[me.doing]
            and abs(you.z - me.z) <= ABOVE[me.doing]
        )

    def _guards(self, me: Fighter, attacker: Fighter) -> bool:
        return me.doing == GUARD and me.face != attacker.face

    def _suffer(self, me: Fighter, attack: int, way: int, guarded: bool) -> None:
        if guarded:
            me.stamina -= 2 * TIRES[attack]
            me.slide = PUSH[attack] // 2 * way
            if me.stamina < 0:
                me.doing, me.stuck = STUNNED, 30
            return
        me.health = max(0, me.health - DAMAGE[attack])
        me.slide = PUSH[attack] * way
        me.doing = DOWN if attack in (SWEEP, THROW) else STUNNED
        me.stuck = STUN[attack]
