from pathlib import Path
import re

import cv2
import matplotlib.pyplot as plt


class ImageHelpers:
    def __init__(self, folder_path):
        self.folder_path = Path(folder_path)

    def load_images(self):
        """Load photos in order, starting with the filename without a suffix."""
        images = []
        self.image_names = []

        def sequence_key(path):
            number = re.search(r"\s*\((\d+)\)$", path.stem)
            if number is None:
                return path.stem, 0
            return path.stem[:number.start()], int(number.group(1))

        for path in sorted(self.folder_path.iterdir(), key=sequence_key):
            if path.suffix.lower() not in {".jpg", ".png", ".jpeg"}:
                continue
            image = cv2.imread(str(path))
            if image is not None:
                images.append(image)
                self.image_names.append(path.name)
        return images

    def show_images(self, images):
        for image in images:
            plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            plt.axis("off")
            plt.show()

    def show_matched_points(self, img1, img2, kp1, kp2, matches):
        img_matches = cv2.drawMatches(
            img1, kp1, img2, kp2, matches, None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.show()
