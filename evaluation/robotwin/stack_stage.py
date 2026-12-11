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
