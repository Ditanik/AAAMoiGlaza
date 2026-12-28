import unittest
import numpy as np
from unittest.mock import patch
from .head import pose_ok,compensated,verify,TEST_POINT,TARGETS
from .precision import Lens, Focus, inside, ZOOM_POINTS
from .personal import ANCHORS,FRESH,FINAL,TRAIN
from .test_personal import calibration_groups,validation_rows


class RotationTests(unittest.TestCase):
    def test_strict_dimensions_and_counts(self):
        from .test_personal import EvidenceTests
        from .personal import fit_personal
        with self.assertRaises(ValueError):
            fit_personal([g[:,:14] for g in calibration_groups(False)],TRAIN,False)
        rows=validation_rows()
        for r in rows[-2:]:
            r["pred"]=[float("nan"),.6]
        self.assertFalse(EvidenceTests().report(rows)[0])

    def test_pose_confirmation(self):
        poses=np.array([[0,0],[.09,0],[-.07,0],[0,.06],[0,-.06],[0,0]])
        self.assertTrue(all(pose_ok(i,p,poses[0],poses[i-1]) for i,p in enumerate(poses)))
        self.assertFalse(pose_ok(2,poses[1],poses[0],poses[1]))
        rows=[dict(trial=i,pose=p.tolist()) for i,p in enumerate(poses[:5]) for _ in range(5)]
        self.assertTrue(verify(rows))
        self.assertFalse(verify(rows[:-1]))
        self.assertTrue(set(ANCHORS+TRAIN).isdisjoint([TEST_POINT,*FRESH,*FINAL,*ZOOM_POINTS]))

    def test_compensation_keeps_screen_offset_and_corrects_rotation(self):
        poses=[[0,0]]*5+[[.12,0],[-.12,0],[0,.1],[0,-.1],[0,0]]
        groups=[np.tile([.5,.5,0,0,*p],(7,1)) for p in poses]
        with patch("gaze_engine_lab.head.align",return_value={}),patch(
            "gaze_engine_lab.head.estimate",side_effect=lambda m,x:x[:2]+x[4:6]):
            model=compensated({},groups)
        self.assertTrue(np.all(np.diag(model["head"]["coef"])<-.75))
        self.assertTrue(np.allclose(model["head"]["origin"],0))

    def test_focus_needs_recent_stable_frames(self):
        f=Focus()
        for i in range(6):
            f.add(i/10,[.42,.51])
        np.testing.assert_allclose(f.fixation(.55),[.42,.51])
        self.assertIsNone(f.fixation(.95))
        f.add(.6,None)
        self.assertIsNone(f.fixation(.61))

    def test_lens_inverts_view_and_does_not_clip_predictions(self):
        lens=Lens()
        for pos in ([.8,.18],[.65,.43]):
            lens.magnify(pos)
            np.testing.assert_allclose(lens.original(lens.onscreen([.95,.1])),[.95,.1])
        self.assertFalse(inside(lens.onscreen([0,1])))
        self.assertGreater(lens.original([2,0])[0],1)
