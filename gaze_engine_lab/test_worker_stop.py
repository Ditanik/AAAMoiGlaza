import os
from threading import Event
from unittest import TestCase
from unittest.mock import patch
from . import runtime


class WorkerStopTests(TestCase):
    def test_stop_wakes_first_frame_wait_without_camera(self):
        worker = runtime.Worker(999, runtime.BASE,"CPU")
        waiting = Event()
        take = worker.capture.take

        def wait_for_input(timeout):
            waiting.set()
            return take(timeout)

        with patch.dict(os.environ, GAZE_FETCH_ON_CAMERA="0"), \
                patch.object(runtime,"Analyzer"), \
                patch.object(worker.capture,"start"), \
                patch.object(worker.capture,"take",side_effect=wait_for_input):
            worker.start()
            try:
                self.assertTrue(waiting.wait(2))
                worker.request_stop()
                worker.join(1)
                self.assertFalse(worker.is_alive())
                self.assertIsNone(worker.error)
            finally:
                worker.request_stop()
                lock = worker.capture.owner_lock
                if lock and lock.locked():
                    lock.release()

    def test_stop_during_weight_setup_never_opens_camera(self):
        worker = runtime.Worker(999,runtime.PERSONAL,"CPU")
        with patch.dict(os.environ, GAZE_FETCH_ON_CAMERA="1"), \
                patch("gaze_engine_lab.camera.face_model",side_effect=lambda **kw:worker.request_stop()), \
                patch("gaze_engine_lab.ov_fetch.verified_model") as fetch, \
                patch.object(worker.capture,"start") as start:
            worker.run()
            fetch.assert_not_called()
            start.assert_not_called()
            self.assertIsNone(worker.error)
