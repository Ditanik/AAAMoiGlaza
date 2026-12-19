import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import unittest
from unittest.mock import patch
import numpy as np
from motion import eye, select, stable
from training import ROUNDS, Predictor, evaluate
import firefly as ff


def feature(p, head):
    x, y = p
    return np.array([.11*(x-.5)-.08*head, .09*(y-.5)+.1*head,
                     .5+head/3,.5,head,0,head*30,0,-55,0])


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = ff.QApplication([])
        x = [feature(p,h) for h,row in zip([0,-.11,.11], ROUNDS) for p in row]
        cls.model = Predictor(x,np.vstack(ROUNDS[:3]))

    def test_roll(self):
        for a in [-.45,0,.4]:
            rot = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
            iris, left, right = np.array([[6,2],[0,0],[10,0]]) @ rot
            np.testing.assert_allclose(eye(iris,left,right), [.1,.2])

    def test_novel_pose_and_targets(self):
        check = [feature(p,.055) for p in ROUNDS[3]]
        hits, med, p90 = evaluate(self.model,check,[1536,864])
        self.assertEqual(hits,9)
        self.assertLess(p90,40)
        self.assertFalse(self.model.supported(feature([.5,.5],.65)))

    def test_motion(self):
        frames = [(i*.04,feature([.5,.55],i*.04)) for i in range(6)]
        self.assertFalse(stable(frames))
        self.assertIsNone(select(frames,self.model))
        self.assertIsNone(select([],self.model))

    def test_flow(self):
        w = ff.Window(False)
        w.resize(1280,720)
        w.show()
        with patch.object(ff,"clock",return_value=1.) as now:
            for j,targets in enumerate(ROUNDS):
                w.start()
                for target in targets:
                    for _ in range(52):
                        now.return_value += .04
                        w.tick()
                        w.frame(now(),feature(target,[0,-.11,.11,.04][j]))
                        if w.mode == "spark":
                            break
                    self.assertEqual(w.mode,"spark")
                    w.grab()
                    now.return_value += .3
                    w.tick()
            self.assertEqual(w.mode,"report")
            self.assertEqual(w.results[0],9)
            w.grab()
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
