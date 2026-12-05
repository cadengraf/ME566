"""Generate, detect, and display ArUco markers."""

import cv2
import matplotlib.pyplot as plt
import numpy as np


class ArucoMarker:
    def __init__(self, marker_id, marker_size, dictionary=cv2.aruco.DICT_6X6_250):
        self.marker_id = marker_id
        self.marker_size = marker_size
        self.dictionary = cv2.aruco.getPredefinedDictionary(dictionary)

    def generate_marker(self):
        """Generate an Aruco marker image."""

        marker = cv2.aruco.generateImageMarker(self.dictionary, self.marker_id, self.marker_size)

        border = 20
        image_size = self.marker_size + 2 * border
        image = np.full((image_size, image_size), 255, dtype=np.uint8)
        marker_end = border + self.marker_size
        image[border:marker_end, border:marker_end] = marker
        return image

    def detect_marker(self, image):
        if image is None:
            raise ValueError("Input image is None.")

        if image.ndim == 2:
            gray = image
            annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 1:
            gray = image[:, :, 0]
            annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] in (3, 4):
            conversion = cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
            gray = cv2.cvtColor(image, conversion)
            annotated = image.copy() if image.shape[2] == 3 else cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        else:
            raise ValueError("Expected a grayscale, BGR, or BGRA image.")

        parameters = cv2.aruco.DetectorParameters()

        detector = cv2.aruco.ArucoDetector(self.dictionary, parameters)
        corners, ids, rejected = detector.detectMarkers(gray)

        print ("Detected markers:", ids)

        if ids is not None:
            cv2.aruco.drawDetectedMarkers(annotated, corners, ids)

        return annotated

    def save_marker(self, marker_image, filename):
        """Save the generated Aruco marker to a file."""
        cv2.imwrite(filename, marker_image)

    def show_marker(self, marker_image, title=None):
        """Display a generated marker or an annotated photo."""
        if marker_image.ndim == 3 and marker_image.shape[2] in (3, 4):
            conversion = cv2.COLOR_BGR2RGB if marker_image.shape[2] == 3 else cv2.COLOR_BGRA2RGBA
            marker_image = cv2.cvtColor(marker_image, conversion)
        plt.imshow(marker_image, cmap='gray')
        plt.axis('off')
        plt.title(title if title is not None else f"Aruco Marker ID: {self.marker_id}")
        plt.show()

    
