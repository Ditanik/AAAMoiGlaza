import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import tempfile
from pathlib import Path
import unittest
from PyQt6.QtTest import QTest
from unittest.mock import patch
import numpy as np
from motion import eye, select, stable
from training import ROUNDS, Predictor, evaluate
import firefly as ff


def feature(p, head):
    x, y = p
    return np.array([.11*(x-.5)-.08*head, .09*(y-.5)+.1*head,
                     .5+head/3,.5,head,0,head*30,0,-55,0,.5,0,0])


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = ff.QApplication([])
        x = [feature(p,h) for h,row in zip([-.11,.11], ROUNDS) for p in row]
        cls.model = Predictor(x,np.vstack(ROUNDS[:2]))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = patch.object(ff.profiles, "ROOT", Path(tmp.name))
        p.start()
        self.addCleanup(p.stop)

    def test_roll(self):
        for a in [-.45,0,.4]:
            rot = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
            iris, left, right = np.array([[6,2],[0,0],[10,0]]) @ rot
            np.testing.assert_allclose(eye(iris,left,right), [.1,.2])

    def test_novel_pose_and_targets(self):
        check = [feature(p,.055) for p in ROUNDS[2]]
        hits, med, p90 = evaluate(self.model,check,[1536,864])
        self.assertEqual(hits,9)
        self.assertLess(p90,40)
        self.assertFalse(self.model.supported(feature([.5,.5],.65)))

    def test_center_correction(self):
        import copy
        model = copy.deepcopy(self.model)
        center = feature([.56,.54],0)
        self.assertTrue(model.recenter(center))
        np.testing.assert_allclose(model.predict(center),[.5,.5])
        self.assertFalse(model.recenter(feature([.96,.97],0)))
        np.testing.assert_allclose(model.predict(center),[.5,.5])

    def test_drift(self):
        frames = [(i*.04,feature([.5,.55],i*.004)) for i in range(6)]
        self.assertTrue(stable(frames))
        a,b = ff.pair_frames([v for _,v in frames])
        self.assertLess(a[4],b[4])
        for v in (a,b):
            self.assertAlmostEqual(v[0],-.08*v[4])
        self.assertIn(4,self.model.cols)

    @patch.object(ff, "LOG")
    def test_extend_and_rollback(self, log):
        w = ff.Window(False)
        w.train = [feature(p,0) for p in np.repeat(ROUNDS[0],2,axis=0)]
        w.targets = list(np.repeat(ROUNDS[0],2,axis=0))
        w.model = Predictor(w.train,w.targets)
        w.checkpoint("base")
        w.reset()
        QTest.keyClick(w,ff.Qt.Key.Key_D)
        self.assertTrue(w.extra)
        w.start()
        for p in w.route():
            w.accept_sample(np.array([feature(p,.095)]*6))
            w.advance()
        self.assertEqual(len(w.train),48)
        self.assertEqual(len(ff.profiles.load("base")[0]),30)
        w.reset()
        QTest.keyClick(w,ff.Qt.Key.Key_U)
        self.assertEqual(len(w.train),48)
        w.start()
        with patch.object(ff,"evaluate",side_effect=[(3,240,350),(5,190,300)]):
            for p in ROUNDS[2]:
                w.accept_sample([feature(p,0)]*6)
                w.advance()
        self.assertEqual(w.results[0],5)
        self.assertEqual(len(w.train),30)
        self.assertEqual(len(ff.profiles.load("latest")[0]),48)
        self.assertIsNotNone(w.countdown)
        w.live = False
        w.auto_tick(w.updated+1)
        self.assertEqual(w.countdown,6)
        w.live = True
        for _ in range(65):
            w.auto_tick(w.updated+.11)
        self.assertTrue(w.extra)
        self.assertEqual(w.mode,"fly")
        self.assertTrue(ff.prefer((6,150,275),(5,190,300)))
        w.close()

    def test_coverage(self):
        for size in ([1536,864],[1920,1080],[2560,1440]):
            p = np.vstack([ff.coverage(size,i) for i in range(3)])*size
            self.assertEqual(len(np.unique(p,axis=0)),25)
            np.testing.assert_allclose(p.min(0),[36,36])
            np.testing.assert_allclose(p.max(0),np.array(size)-36)

    def test_occlusion(self):
        from guard import overlaps
        hand = np.array([[0,0],[20,5],[5,30]])
        eyes = [[100,100],[180,100]]
        self.assertFalse(overlaps(eyes,[hand]))
        self.assertTrue(overlaps(eyes,[hand+95]))
        self.assertTrue(overlaps(eyes,[hand+[135,90]]))

    def test_motion(self):
        frames = [(i*.04,feature([.5,.55],i*.04)) for i in range(6)]
        self.assertFalse(stable(frames))
        self.assertIsNone(select(frames,self.model))
        self.assertIsNone(select([],self.model))

    @patch.object(ff, "LOG")
    def test_flow(self, log):
        w = ff.Window(False)
        w.resize(1280,720)
        w.show()
        with patch.object(ff,"clock",return_value=1.) as now:
            for j,targets in enumerate(ROUNDS):
                w.grab()
                w.start()
                for target in targets:
                    for _ in range(52):
                        now.return_value += .04
                        w.tick()
                        w.frame(now(),feature(target,[-.11,.11,.04][j]))
                        if j==1 and w.armed:
                            w.grab()
                            QTest.keyClick(w,ff.ARROWS[(w.arrow+1)%4])
                            self.assertEqual(w.mode,"fly")
                            QTest.keyClick(w,ff.ARROWS[w.arrow])
                        if w.mode == "spark":
                            break
                    self.assertEqual(w.mode,"spark")
                    w.grab()
                    now.return_value += .3
                    w.tick()
            self.assertEqual(w.mode,"report")
            self.assertEqual(w.results[0],9)
            w.grab()
            log.write_text.assert_called_once()
            self.assertGreaterEqual(len(w.train),60)
            self.assertTrue(w.flights)
            self.assertIsNone(w.countdown)
            QTest.keyClick(w,ff.Qt.Key.Key_T)
            self.assertEqual((w.mode,w.round,len(w.check)),("ready",2,0))
            w.enter_keys()
            for _ in range(22):
                now.return_value += .04
                w.frame(now(),feature([.5,.55],0))
                w.tick()
            self.assertEqual(w.key,4)
            w.frame(now(),None)
            self.assertIsNone(w.key)
            self.assertEqual(w.progress,0)
            w.tick()
            w.grab()
            w.press(0)
            w.press(1)
            self.assertEqual(w.text,"Б")
            w.close()


if __name__ == "__main__":
    unittest.main()
