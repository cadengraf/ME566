"""Geometry tests use known 3D points, poses, distortion, and disconnected tracks."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from homeworks.homework_5.utils.reconstruction import Reconstruction3D


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[600., 0, 320], [0, 610, 240], [0, 0, 1]])
        self.distortion = np.array([-.08, .01, .001, -.001, 0.])
        rng = np.random.default_rng(566)
        self.xyz = rng.uniform([-1, -.7, 4], [1, .7, 7], (100, 3))
        self.reconstruction = Reconstruction3D(self.K, self.distortion)
        rows = []
        for frame in range(20):
            rvec = np.array([0., frame*.003, 0.])
            rotation, _ = cv2.Rodrigues(rvec)
            translation = -rotation @ np.array([frame*.04, 0., 0.])
            pixels, _ = cv2.projectPoints(self.xyz, rvec, translation, self.K, self.distortion)
            for point_id, point in enumerate(pixels[:, 0]):
                if point_id >= 80 and frame < 5:
                    continue
                rows.append(dict(frame=frame, point_id=point_id, tracked=True,
                                 x_px=point[0], y_px=point[1]))
        self.tracks = pd.DataFrame(rows)

    def pair(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.reconstruction.reconstruct_two_frames(self.tracks, 0, 10)

    def test_distorted_two_view_recovers_structure_and_pose(self):
        result = self.pair()
        points = result['points'].set_index('point_id')
        self.assertGreaterEqual(len(points), 70)
        np.testing.assert_allclose(points[['x', 'y', 'z']], self.xyz[points.index]/.4, atol=1e-3)
        self.assertLess(points.mean_error_px.max(), .01)
        np.testing.assert_allclose(np.linalg.norm(result['poses'][10][:, 3]), 1.)

    def test_multiview_registers_and_adds_new_points(self):
        pair = self.pair()
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.reconstruction.reconstruct_video(self.tracks, pair)
        self.assertEqual(len(result['components']), 1)
        self.assertEqual(result['coverage'].registered.sum(), 20)
        points = result['components'][0]['points'].set_index('point_id')
        self.assertGreater(len(points), len(pair['points']))
        self.assertGreaterEqual(points.views.max(), 10)
        np.testing.assert_allclose(points[['x', 'y', 'z']], self.xyz[points.index]/.4, atol=1e-3)

    def test_disconnected_tracks_are_separate_maps(self):
        pair = self.pair()
        other = self.tracks.copy()
        other.frame += 40
        other.point_id += 1000
        tracks = pd.concat([self.tracks, other], ignore_index=True)
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.reconstruction.reconstruct_video(tracks, pair)
        self.assertEqual(len(result['components']), 2)
        self.assertEqual(result['coverage'].registered.sum(), 40)
        ids0 = set(result['components'][0]['points'].point_id)
        ids1 = set(result['components'][1]['points'].point_id)
        self.assertFalse(ids0 & ids1)

    def test_matches_join_by_id_after_row_shuffle(self):
        r = self.reconstruction
        r.prepare_tracks(self.tracks.sample(frac=1., random_state=566))
        ids, a, b = r.get_correspondences(0, 10)
        self.assertEqual(len(ids), 80)
        np.testing.assert_allclose(a, self.xyz[ids, :2]/self.xyz[ids, 2, None], atol=1e-7)
        self.assertEqual(a.shape, b.shape)

    def test_infinite_triangulation_is_missing(self):
        first = np.c_[np.eye(3), np.zeros(3)]
        second = np.c_[np.eye(3), np.array([-1., 0, 0])]
        points = self.reconstruction.triangulate_points(first, second, [[0., 0.]], [[0., 0.]])
        self.assertTrue(np.isnan(points).all())

    def test_pure_rotation_is_rejected(self):
        tracks = self.tracks[self.tracks.frame.isin([0, 10])].copy()
        rotation, _ = cv2.Rodrigues(np.array([0., .1, 0.]))
        pixels, _ = cv2.projectPoints(self.xyz, np.array([0., .1, 0.]), np.zeros(3), self.K, self.distortion)
        index = tracks.frame == 10
        tracks.loc[index, ['x_px', 'y_px']] = pixels[tracks.loc[index, 'point_id'], 0]
        with self.assertRaises(ValueError):
            self.reconstruction.reconstruct_two_frames(tracks, 0, 10)

    def test_comparison(self):
        pair = self.pair()
        with contextlib.redirect_stdout(io.StringIO()):
            sequence = self.reconstruction.reconstruct_video(self.tracks, pair)
            comparison = self.reconstruction.compare_reconstructions(pair, sequence)
        self.assertEqual(len(comparison), len(pair['points']))
        self.assertLess(comparison.displacement_arbitrary_units.max(), .001)


    def test_blank_canvas_uses_sampled_colors(self):
        from unittest.mock import patch
        from PIL import Image
        import base64
        pair = self.pair()
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp)/"colors.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 20., (640, 480))
            self.assertTrue(writer.isOpened())
            for _ in range(20):
                writer.write(np.full((480, 640, 3), [10, 20, 30], dtype=np.uint8))
            writer.release()
            with patch('IPython.display.display') as display:
                self.reconstruction.show_reconstruction(pair, video_path=video, size=128, rotation_frames=4)
            html = display.call_args.args[0].data
            encoded = html.split('base64,', 1)[1].split('"', 1)[0]
            image = Image.open(io.BytesIO(base64.b64decode(encoded)))
            self.assertEqual(image.size, (128, 128))
            self.assertEqual(image.convert('RGB').getpixel((0, 0)), (255, 255, 255))
            self.assertGreaterEqual(image.n_frames, 2)
            rgb = pair['points'][['red', 'green', 'blue']].to_numpy()
            np.testing.assert_allclose(rgb, np.tile([30, 20, 10], (len(rgb), 1)), atol=3)

if __name__ == '__main__':
    unittest.main()
