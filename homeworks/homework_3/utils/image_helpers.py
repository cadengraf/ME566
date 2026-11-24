import os
import re
import cv2
import matplotlib.pyplot as plt

class ImageHelpers: 
    def __init__(self, folder_path):
        self.folder_path = folder_path

    # Load images from the specified folder
    def load_images(self):
        images = []
        self.image_names = []

        def sequence_key(filename):
            stem = os.path.splitext(filename)[0]
            number = re.search(r"\s*\((\d+)\)$", stem)
            return (stem[:number.start()] if number else stem, int(number.group(1)) if number else 0)

        for filename in sorted(os.listdir(self.folder_path), key=sequence_key):
            if filename.lower().endswith((".jpg", ".png", ".jpeg")):
                img_path = os.path.join(self.folder_path, filename)
                img = cv2.imread(img_path)
                if img is not None:
                    images.append(img)
                    self.image_names.append(filename)
        return images
        
    def show_images(self, images):
        for img in images:
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            plt.axis('off')
            plt.show()

    def show_matched_points(self, img1, img2, kp1, kp2, matches):
        # Draw matches
        img_matches = cv2.drawMatches(img1, kp1, img2, kp2, matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()
