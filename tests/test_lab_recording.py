"""Recording v2 labels from synthetic contact samples (NumPy only; no simulator)."""
import unittest

import numpy as np

from robolab.lab_recording import expected_contacts, finger_parts, pad_points, stable_tick
from robolab.parts import Part, PartTable

BAR = PartTable('bar', (Part('thick', 'thick', ('bar_thick',), 0), Part('thin', 'thin', ('bar_thin',), 1)))
SPAN = 4


def contact(finger, geom, position, force=1., region='pad', role='finger_target', load=True):
    return dict(finger=finger, other_geom_name=geom, pair_role=role, surface_region=region, load_bearing=load,
                normal_force_N=force, position_world_m=list(position), position_gripper_m=list(position))


def sample(contacts, offset=0.):
    """A gripper translated by `offset` along world x, no rotation."""
    transform = np.eye(4)
    transform[0, 3] = offset
    return dict(contacts=contacts, T_world_gripper=transform.tolist())


def grasp(part='thick', left=(0., .03, 0.), right=(0., -.03, 0.)):
    geom = 'bar_'+part
    return [contact('finger_1', geom, left), contact('finger_2', geom, right)]


class LabelTests(unittest.TestCase):
    def test_finger_parts_and_masks_follow_the_verdict_threshold(self):
        contacts = grasp('thick')+[contact('finger_1', 'bar_thin', (0, 0, 0)),
                                   contact('finger_2', 'bar_thin', (0, 0, 0), force=.1),
                                   contact('finger_2', 'bar_thin', (0, 0, 0), region='other_finger')]
        pressed, masks = finger_parts(contacts, BAR)
        self.assertEqual(pressed, {'finger_1': ['thick', 'thin'], 'finger_2': ['thick']})
        self.assertEqual(masks, [3, 1])
        self.assertEqual(finger_parts([], BAR), ({'finger_1': [], 'finger_2': []}, [0, 0]))

    def test_pad_points_are_force_weighted(self):
        contacts = [contact('finger_1', 'bar_thick', (0., 0., 0.), force=1.),
                    contact('finger_1', 'bar_thick', (.03, 0., 0.), force=2.),
                    contact('finger_1', 'bar_thin', (9., 9., 9.), force=5.)]
        first, second = pad_points(contacts, BAR, {'thick'})
        np.testing.assert_allclose(first, [.02, 0., 0.])
        self.assertIsNone(second)

    def test_stable_tick_needs_the_same_requested_part_for_the_whole_span(self):
        pressed = [finger_parts(c, BAR)[0] for c in
                   [[], grasp('thick'), grasp('thick'), [], grasp('thick'), grasp('thick'), grasp('thick'),
                    grasp('thick'), grasp('thick'), grasp('thick')]]
        self.assertEqual(stable_tick(pressed, BAR, 'thick', SPAN), 4)
        self.assertIsNone(stable_tick(pressed, BAR, 'thin', SPAN))
        mixed = [finger_parts(grasp('thick')[:1]+grasp('thin')[1:], BAR)[0]]*10
        self.assertIsNone(stable_tick(mixed, BAR, 'thick', SPAN))

    def test_expected_contacts_before_and_after_the_stable_tick(self):
        samples = [sample([], offset=-.1+.02*k) for k in range(4)]                 # approaching, no contact
        samples += [sample(grasp('thick'), offset=-.02+.0*k) for k in range(6)]     # holding from tick 4
        samples.append(sample(grasp('thick')[:1], offset=-.02))                     # finger 2 lets go
        pressed = [finger_parts(s['contacts'], BAR)[0] for s in samples]
        tick, labels = expected_contacts(samples, pressed, BAR, 'thick', SPAN)
        self.assertEqual(tick, 4)
        # Before the stable tick: the stable contact points seen from the gripper of that tick.
        for index in range(4):
            offset = -.1+.02*index
            np.testing.assert_allclose(labels[index], [-offset, .03, 0., -offset, -.03, 0.], atol=1e-9)
        np.testing.assert_allclose(labels[4], [0., .03, 0., 0., -.03, 0.])
        # A finger that lets go keeps its last contact point.
        np.testing.assert_allclose(labels[-1], labels[-2])
        none_tick, none_labels = expected_contacts(samples[:4], pressed[:4], BAR, 'thick', SPAN)
        self.assertIsNone(none_tick)
        self.assertEqual(none_labels, [None]*4)


if __name__ == '__main__':
    unittest.main()
