import os
import cv2
import matplotlib.pyplot as plt

class VideoHelper:
    def __init__(self, video_path):
        self.video_path = video_path
        self.cap = None

    def load_video(self):
        """Open the video from the beginning, releasing any previous capture."""
        self.close_video()
        if not os.path.isfile(self.video_path):
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        self.cap = cv2.VideoCapture(os.fspath(self.video_path))
        if not self.cap.isOpened():
            self.close_video()
            raise IOError(f"Cannot open video file: {self.video_path}")

    def show_video(self, width=640, height=480):
        """Embed a video player in notebook output with play/pause/seek controls.

        Playback uses the notebook's browser, which must support the file's
        codec. Embedding includes the video bytes in output, so large videos
        increase notebook size. This does not advance an open frame capture.
        """
        from IPython.display import Video, display

        if not os.path.isfile(self.video_path):
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        display(Video(filename=os.fspath(self.video_path), embed=True, height=height,width=width))

    def read_video(self):
        """Return all remaining frames as a list; this can use substantial RAM.

        Use iter_frames() or read_frame() for processing long videos. Reading
        advances the capture; call load_video() to start again.
        """
        return list(self.iter_frames())

    def iter_frames(self):
        """Yield remaining frames one at a time without storing the full video.

        Call close_video() when finished, including if processing raises an error.
        """
        while True:
            frame = self.read_frame()
            if frame is None:
                break
            yield frame

    def read_frame(self):
        """Return the next frame, or None at end of video."""
        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError("Video not loaded. Call load_video() first.")
        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame

    def show_frame(self, frame):
        if frame is None or frame.size == 0:
            raise ValueError("Cannot display an empty frame.")
        if frame.ndim == 2:
            plt.imshow(frame, cmap='gray')
        else:
            plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()

    def save_frame(self, frame, filename):
        if frame is None or frame.size == 0:
            raise ValueError("Cannot save an empty frame.")
        if not cv2.imwrite(os.fspath(filename), frame):
            raise IOError(f"Could not save frame: {filename}")

    def close_video(self):
        """Release the capture; safe to call repeatedly."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
