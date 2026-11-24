"""Canvas bounds, homography warping, and feather blending for homework 3."""
from itertools import combinations
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .FeatureMatching import match_image_sequence


class Panorama:
    def __init__(self, images, image_names=None, image_indices=(0, 1, 2, 3), max_dimension=1200):
        self.image_indices = list(image_indices)
        if len(self.image_indices) < 2 or len(set(self.image_indices)) != len(self.image_indices):
            raise ValueError("Choose at least two distinct image indices in capture order.")
        if any(i < 0 or i >= len(images) for i in self.image_indices):
            raise ValueError("A selected image index is outside the loaded sequence.")
        if max_dimension < 1:
            raise ValueError("max_dimension must be positive.")
        names = image_names if image_names is not None else [f"Image {i}" for i in range(len(images))]
        selected_images = [images[i] for i in self.image_indices]
        self.image_names = [names[i] for i in self.image_indices]
        self.matching_results = match_image_sequence(selected_images, self.image_names, max_dimension)
        image_pairs = self.matching_results["image_pairs"]
        self.images = [pair.source_image for pair in image_pairs]
        self.images.append(image_pairs[-1].destination_image)
        self.homographies = self.matching_results["homographies_to_reference"]
        self.reference_name = self.matching_results["reference_name"]
        self.stitched_image = None
        self.calculate_canvas()

    def calculate_canvas(self):
        transformed_corners = []
        for image, homography in zip(self.images, self.homographies):
            corners = self.get_image_corners(image)
            transformed_corners.append(self.transform_corners(corners, homography))

        # Bounds include every image, including any negative reference coordinates.
        all_corners = np.concatenate(transformed_corners)
        self.min_coordinates = np.floor(all_corners.min(axis=0)).astype(int) - 2
        self.max_coordinates = np.ceil(all_corners.max(axis=0)).astype(int) + 2
        self.canvas_width, self.canvas_height = (self.max_coordinates - self.min_coordinates + 1).tolist()
        if self.canvas_width * self.canvas_height > 30_000_000:
            raise ValueError("Canvas exceeds 30 million pixels; use fewer images or a smaller working size.")
        self.canvas_translation = np.array([
            [1., 0., -self.min_coordinates[0]],
            [0., 1., -self.min_coordinates[1]],
            [0., 0., 1.],
        ])
        self.canvas_homographies = []
        for homography in self.homographies:
            self.canvas_homographies.append(self.canvas_translation @ homography)

    def get_image_corners(self, image):
        height, width = image.shape[:2]
        return np.float32([[0, 0], [width, 0], [width, height], [0, height]])

    def transform_corners(self, corners, homography):
        # A sign change means an interior line maps to infinity; corners alone
        # would then give a misleading finite bounding box.
        homography = np.asarray(homography, dtype=np.float64)
        homogeneous_corners = np.column_stack((corners, np.ones(4)))
        transformed_corners = homogeneous_corners @ homography.T
        scale_factors = transformed_corners[:, 2]
        if not np.isfinite(homography).all() or scale_factors.min() <= 0 <= scale_factors.max():
            raise ValueError("An image crosses the projection horizon. Choose a shorter sequence.")
        points = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), homography).reshape(-1, 2)
        if not np.isfinite(points).all():
            raise ValueError("Nonfinite projected image coordinates.")
        return points

    def get_canvas_info(self):
        canvas_info = {
            "images": len(self.images),
            "reference": self.reference_name,
            "canvas width (px)": self.canvas_width,
            "canvas height (px)": self.canvas_height,
            "reference xmin": self.min_coordinates[0],
            "reference ymin": self.min_coordinates[1],
            "translation x": -self.min_coordinates[0],
            "translation y": -self.min_coordinates[1],
        }
        return pd.DataFrame([canvas_info])

    def check_containment(self):
        rows = []
        for name, image, homography in zip(self.image_names, self.images, self.canvas_homographies):
            points = self.transform_corners(self.get_image_corners(image), homography)
            min_x, min_y = points.min(axis=0)
            max_x, max_y = points.max(axis=0)
            contained = min_x >= 0 and min_y >= 0
            contained = contained and max_x < self.canvas_width and max_y < self.canvas_height
            rows.append({
                "image": name,
                "xmin": min_x, "ymin": min_y,
                "xmax": max_x, "ymax": max_y,
                "fully contained": bool(contained),
            })
        return pd.DataFrame(rows).round(2)

    def warp_image(self, index=0):
        """Warp one selected image into the complete, initially black canvas."""
        return cv2.warpPerspective(
            self.images[index], self.canvas_homographies[index],
            (self.canvas_width, self.canvas_height),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )

    def get_overlap_info(self):
        """Estimate overlap in each source image's coordinates for every pair."""
        rows = []
        for i, j in combinations(range(len(self.images)), 2):
            first_corners = self.get_image_corners(self.images[i])
            second_corners = self.get_image_corners(self.images[j])
            homography = np.linalg.inv(self.homographies[j]) @ self.homographies[i]
            first_in_second = self.transform_corners(first_corners, homography)
            second_in_first = self.transform_corners(second_corners, np.linalg.inv(homography))
            first_overlap_area = cv2.intersectConvexConvex(first_corners, second_in_first)[0]
            second_overlap_area = cv2.intersectConvexConvex(second_corners, first_in_second)[0]
            first_overlap = first_overlap_area / cv2.contourArea(first_corners)
            second_overlap = second_overlap_area / cv2.contourArea(second_corners)
            rows.append({
                "image A": self.image_names[i], "image B": self.image_names[j],
                "A covered (%)": 100 * first_overlap,
                "B covered (%)": 100 * second_overlap,
                "maximum overlap (%)": 100 * max(first_overlap, second_overlap),
            })
        return pd.DataFrame(rows)

    def get_blend_weights(self, image, feather_width):
        height, width = image.shape[:2]
        rows, columns = np.indices((height, width), dtype=np.float32)
        horizontal_distance = np.minimum(columns + 1, width - columns)
        vertical_distance = np.minimum(rows + 1, height - rows)
        edge_distance = np.minimum(horizontal_distance, vertical_distance)
        return np.minimum(edge_distance / feather_width, 1)

    def stitch(self, max_overlap=0.8, feather_width=80):
        """Blend manually warped images; no OpenCV Stitcher is used."""
        if len(self.images) < 4:
            raise ValueError("Question 5 requires at least four images.")
        if not 0 < max_overlap <= 1 or feather_width <= 0:
            raise ValueError("Use 0 < max_overlap <= 1 and a positive feather width.")
        if (self.get_overlap_info()["maximum overlap (%)"] > 100 * max_overlap).any():
            raise ValueError("Estimated pair overlap exceeds the permitted limit; select different images.")
        canvas_size = (self.canvas_width, self.canvas_height)
        color_sum = np.zeros((self.canvas_height, self.canvas_width, 3), np.float32)
        weight_sum = np.zeros((self.canvas_height, self.canvas_width), np.float32)
        for image, homography in zip(self.images, self.canvas_homographies):
            blend_weights = self.get_blend_weights(image, feather_width)
            weighted_image = image.astype(np.float32) * blend_weights[:, :, None]
            color_sum += cv2.warpPerspective(weighted_image, homography, canvas_size)
            weight_sum += cv2.warpPerspective(blend_weights, homography, canvas_size)

        # Divide only where an image covers the canvas, leaving empty areas black.
        covered_pixels = weight_sum > 0
        color_sum[covered_pixels] /= weight_sum[covered_pixels, None]
        self.stitched_image = np.clip(np.rint(color_sum), 0, 255).astype(np.uint8)
        return self.stitched_image

    def show_image(self, image, title="Panorama"):
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")
        plt.tight_layout()
        plt.show()
        plt.close(fig)

    def save(self, path):
        if self.stitched_image is None:
            raise ValueError("Call stitch() before saving a panorama.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), self.stitched_image):
            raise ValueError(f"Could not save {path}")
        return str(path)
