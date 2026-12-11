"""Read the current stacking subgoal from live RobotWin simulator state."""

import numpy as np


class StackStageOracle:
    def __init__(self, env):
        self.env = env
        self.table_z = float(env.block1.get_pose().p[2])
        self.center_xy = np.asarray(env.block1_target_pose[:2])
        self.red_lifted = False
        self.red_placed = False
        self.green_lifted = False
        self.green_contact_before_red_placed = False

    def _hand_contacts(self, actor, contacts):
        entity = actor.actor
        return any(
            ((first == entity and second.name in self.env.robot.gripper_name)
             or (second == entity and first.name in self.env.robot.gripper_name))
            and bool(contact.points)
            for contact in contacts
            for first, second in [tuple(body.entity for body in contact.bodies)]
        )

    def _state(self):
        env = self.env
        red, green = env.block1.get_pose().p, env.block2.get_pose().p
        contacts = env.scene.get_contacts()
        red_in_hand = self._hand_contacts(env.block1, contacts)
        red_placed = (
            np.all(np.abs(red[:2] - self.center_xy) < 0.025)
            and abs(red[2] - self.table_z) < 0.012
            and not red_in_hand
        )
        green_in_hand = self._hand_contacts(env.block2, contacts)
        red_lifted = red_in_hand and red[2] > self.table_z + 0.025
        green_lifted = green_in_hand and green[2] > self.table_z + 0.025
        return red_lifted, red_placed, green_in_hand, green_lifted

    def stage_id(self):
        red_lifted, red_placed, _, green_lifted = self._state()
        if not red_placed:
            return int(red_lifted or self.red_lifted)
        return 2 + int(green_lifted or self.green_lifted)

    def observe_action(self):
        red_lifted, red_placed, green_in_hand, green_lifted = self._state()
        self.green_contact_before_red_placed |= bool(green_in_hand and not red_placed
                                                     and not self.red_placed)
        self.red_lifted |= bool(red_lifted)
        self.red_placed |= bool(red_placed)
        self.green_lifted |= bool(green_lifted and red_placed)


class GraphStackStageOracle(StackStageOracle):
    """Resolve graph-defined phases with live predicates for RobotWin stacking."""

    def __init__(self, env, phases):
        super().__init__(env)
        objects = list(dict.fromkeys(phase["entities"].get("object") for phase in phases))
        if len(objects) != 2 or None in objects:
            raise ValueError("Stacking graph must identify two target objects")
        self.actor_indices = {name: i for i, name in enumerate(objects)}
        self.phases = phases
        self.arms = ["left" if actor.get_pose().p[0] < 0 else "right"
                     for actor in (env.block1, env.block2)]
        self.approached = [False, False]
        self.held = [False, False]
        self.arrived = [False, False]
        known = set()
        for phase in phases:
            if not set(phase["depends_on"]).issubset(known):
                raise ValueError(f"Phase order does not satisfy graph dependencies: {phase['name']}")
            known.add(phase["name"])

    def stage(self):
        _, red_placed, _, _ = self._state()
        env = self.env
        contacts = env.scene.get_contacts()
        finished = set()
        for phase in self.phases:
            if not set(phase["depends_on"]).issubset(finished):
                continue
            index = self.actor_indices[phase["entities"]["object"]]
            actor = (env.block1, env.block2)[index]
            position = actor.get_pose().p
            template = phase["template"]
            arm = self.arms[index]
            if template == "approach":
                tcp = getattr(env.robot, f"get_{arm}_tcp_pose")()
                contact = self._hand_contacts(actor, contacts)
                self.approached[index] |= bool(contact or np.linalg.norm(tcp[:3] - position) < 0.10)
                done = self.approached[index]
            elif template == "grasp":
                gripper = getattr(env.robot, f"get_{arm}_gripper_val")()
                # An empty close leaves the grasp stage pending.
                self.held[index] |= bool(gripper < 0.8 and self._hand_contacts(actor, contacts))
                done = self.held[index]
            elif template == "move":
                target_xy = env.block1.get_pose().p[:2] if index else self.center_xy
                self.arrived[index] |= bool(np.linalg.norm(position[:2] - target_xy) < 0.035)
                done = self.arrived[index]
            elif template == "place":
                done = env.check_success() if index else red_placed
            else:
                raise ValueError(f"No live stacking predicate for graph phase {phase['name']!r}")
            if not done:
                return phase
            finished.add(phase["name"])
        return self.phases[-1]
