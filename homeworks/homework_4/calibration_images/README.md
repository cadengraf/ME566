Put photographs of the printed ArUco marker (ID 42, DICT_6X6_250 by default)
from the motion experiment's camera in this folder. Do not use the generated
marker PNG itself as a calibration photograph.

Take about 20–30 sharp photographs with different tilts around both axes,
distances, and locations across the image, including near its edges. Keep the
entire black square and white margin visible. Straight-on views alone or only
sideways motion provide poor calibration geometry. The utility requires at
least ten images with the target marker detected; this count alone does not
guarantee a good calibration.

Set `marker_length_m` in the notebook to the measured printed black-square side,
excluding the white margin. This value is reused for camera motion. Keep the
camera resolution, zoom, and focus settings the same for both recordings.

Run calibration before motion tracking. It saves `camera_calibration.npz` in the
notebook working directory, which is assumed to be `homeworks/homework_4`.
Keep the marker stationary during the motion experiment and check displacement
against a ruler. A single marker supplies only four corners per image, so varied
views and independent measurement checks are especially useful.
