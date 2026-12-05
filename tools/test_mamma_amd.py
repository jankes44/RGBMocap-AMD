"""CPU regression checks for AMD routing and manual camera interchange."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from unittest.mock import Mock
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class MammaAMDTests(unittest.TestCase):
    def test_publication_can_restore_preview_before_job_finishes(self):
        from mocap.mamma_ui import MammaWorkspace
        inspector = Mock()
        window = SimpleNamespace(busy=True, contact_saving=False,
                                 stop_playback=Mock(), mamma_tokens={},
                                 mamma_worker=lambda: inspector, status=Mock(),
                                 update_readiness=Mock())
        with patch('mocap.mamma_ui.video_paths', return_value=['a.mp4', 'b.mp4']):
            self.assertFalse(MammaWorkspace.load_mamma_videos(window, ['a.mp4', 'b.mp4']))
            inspector.request.assert_not_called()
            self.assertTrue(MammaWorkspace.load_mamma_videos(window, ['a.mp4', 'b.mp4'], restore={'entries': []}))
            inspector.request.assert_called_once_with('videos', ['a.mp4', 'b.mp4'])

    def test_all_mamma_stages_use_registered_runtime(self):
        from mocap import amd_runtime, mamma_pipeline
        with patch.dict(os.environ, RGB_MOCAP_BACKEND='rocm'), patch(
                'mocap.mamma_runtime.configuration', return_value={'python': 'isolated-python'}):
            for stage in mamma_pipeline.STAGES:
                command = amd_runtime.command(Path.cwd(), stage, ['--request', 'job.json'])
                self.assertEqual(command[0], 'isolated-python')
                self.assertEqual(command[-3:], [stage, '--request', 'job.json'])
            for key in ('exmr', 'gvhmr', 'gvhmr_fp32', 'instanthmr'):
                self.assertTrue(amd_runtime.model_available(key))

    def test_cuda_configuration_does_not_read_amd_receipt(self):
        from mocap.mamma_runtime import configuration
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, RGB_MOCAP_BACKEND='cuda'), patch(
                'mocap.mamma_amd_runtime.configuration', side_effect=AssertionError('AMD route')):
            with self.assertRaisesRegex(RuntimeError, 'Setup_MAMMA'):
                configuration(Path(folder))

    def _camera(self, distortion):
        from mocap.mamma_camera import run
        import yaml
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work/'inputs.json').write_text(json.dumps([{'id': 'cam', 'size': [640, 480]}]))
            camera = dict(intrinsic_matrix=[[500, 0, 320], [0, 500, 240], [0, 0, 1]],
                          extrinsics_matrix=[[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3]],
                          image_size=[640, 480], distortion_coeffs=distortion)
            job = dict(inputs=[], frames=10, options=dict(camera_mode='manual', calibration=dict(cameras={'cam': camera})))
            with patch('mocap.mamma_inputs.match_calibration'), patch('mocap.mamma_pipeline.run_script'):
                run(work, work, job, lambda *a, **k: None)
            return yaml.safe_load((work/'calibration.yaml').read_text())['cameras']['cam']

    def test_zero_opencv_distortion_converts_to_capture_schema(self):
        for count in (4, 5):
            camera = self._camera([0.] * count)
            self.assertEqual(camera['distortion_coeffs'], [0.] * 4)
            self.assertEqual(camera['translation'], [-1., -2., -3.])

    def test_nonzero_distortion_is_not_silently_discarded(self):
        with self.assertRaisesRegex(ValueError, 'undistorted'):
            self._camera([0., 0., 0., 0., .1])


if __name__ == '__main__':
    unittest.main()
