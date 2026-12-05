"""Match Shi-Tomasi corners and estimate image-to-image homographies."""

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class FeatureMatching:
    def __init__(self, source_image, destination_image):
        self.source_image = source_image
        self.destination_image = destination_image
        self.homography = None

    def find_homography(self, ratio=0.75, ransac_threshold=3.0):
        """Return homography mapping source_image pixels to destination_image pixels."""
        self.homography = None
        features = []
        sift = cv2.SIFT_create()
        for image in (self.source_image, self.destination_image):
            if image is None:
                raise ValueError("Both images must be loaded before matching.")
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            corners = cv2.goodFeaturesToTrack(
                gray, maxCorners=3000, qualityLevel=0.005, minDistance=6,
            )
            if corners is None or len(corners) < 4:
                raise ValueError("Not enough corners to estimate a homography.")
            # The corners provide locations; SIFT describes the patches for matching.
            keypoints = [cv2.KeyPoint(float(x), float(y), 16) for x, y in corners[:, 0, :]]
            features.append(sift.compute(gray, keypoints))

        self.source_keypoints, source_descriptors = features[0]
        self.destination_keypoints, destination_descriptors = features[1]
        if (
            source_descriptors is None
            or destination_descriptors is None
            or len(destination_descriptors) < 2
        ):
            raise ValueError("Not enough descriptors to match the images.")
        descriptor_matcher = cv2.BFMatcher(cv2.NORM_L2)
        candidates = descriptor_matcher.knnMatch(source_descriptors, destination_descriptors, k=2)
        self.matches = []
        for pair in candidates:
            if len(pair) < 2:
                continue
            best_match, second_match = pair
            if best_match.distance < ratio * second_match.distance:
                self.matches.append(best_match)
        self.matches.sort(key=lambda match: match.distance)
        if len(self.matches) < 4:
            raise ValueError("Fewer than four matches; check image overlap.")
        source_points = []
        destination_points = []
        for match in self.matches:
            source_points.append(self.source_keypoints[match.queryIdx].pt)
            destination_points.append(self.destination_keypoints[match.trainIdx].pt)
        self.source_points = np.float32(source_points).reshape(-1, 1, 2)
        self.destination_points = np.float32(destination_points).reshape(-1, 1, 2)
        homography, mask = cv2.findHomography(
            self.source_points, self.destination_points, cv2.RANSAC, ransac_threshold,
        )
        if (
            homography is None
            or mask is None
            or not np.isfinite(homography).all()
            or np.linalg.matrix_rank(homography) < 3
        ):
            raise ValueError("Could not estimate a valid homography.")
        self.inlier_mask = mask.ravel().astype(bool)
        if self.inlier_mask.sum() < 4:
            raise ValueError("Fewer than four RANSAC inliers.")
        self.homography = homography
        projected = cv2.perspectiveTransform(self.source_points, homography)
        self.reprojection_errors = np.linalg.norm(projected - self.destination_points, axis=2).ravel()
        return homography

    def draw_matches(self, max_matches=40):
        if self.homography is None:
            raise ValueError("Call find_homography() before drawing matches.")
        if max_matches < 1:
            raise ValueError("max_matches must be positive.")
        inliers = [m for m, keep in zip(self.matches, self.inlier_mask) if keep]
        indices = np.linspace(0, len(inliers) - 1, min(max_matches, len(inliers)), dtype=int)
        return cv2.drawMatches(
            self.source_image, self.source_keypoints, self.destination_image, self.destination_keypoints,
            [inliers[i] for i in indices], None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )


def normalize_homography(homography):
    scale = homography[2, 2]
    if abs(scale) < 1e-12:
        scale = np.linalg.norm(homography)
    return homography / scale


def match_image_sequence(images, image_names=None, max_dimension=1200):
    """Match neighbors and compose transforms into the middle image's frame.

    Matrices and errors use resized-image coordinates except for the matrices
    explicitly returned in original-image coordinates.
    """
    if len(images) < 2:
        raise ValueError("At least two images are required.")
    names = list(image_names) if image_names is not None else [f"Image {i}" for i in range(len(images))]
    if len(names) != len(images):
        raise ValueError("Provide one name per image.")
    working_images = []
    resize_matrices = []
    for image in images:
        height, width = image.shape[:2]
        scale = min(1.0, max_dimension / max(height, width))
        size = (round(width * scale), round(height * scale))
        working_images.append(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
        sx, sy = size[0] / width, size[1] / height
        # Map pixel centers between the original and resized grids.
        resize_matrices.append(np.array([
            [sx, 0, (sx - 1) / 2],
            [0, sy, (sy - 1) / 2],
            [0, 0, 1.0],
        ]))

    cv2.setRNGSeed(566)
    image_pairs = []
    summary_rows = []
    for i in range(len(working_images) - 1):
        matcher = FeatureMatching(working_images[i], working_images[i + 1])
        try:
            matcher.find_homography()
        except ValueError as error:
            raise ValueError(f"{names[i]} -> {names[i + 1]}: {error}") from error
        image_pairs.append(matcher)
        errors = matcher.reprojection_errors[matcher.inlier_mask]
        summary_rows.append({
            "source": names[i],
            "destination": names[i + 1],
            "matches": len(matcher.matches),
            "inliers": int(matcher.inlier_mask.sum()),
            "inlier fraction": matcher.inlier_mask.mean(),
            "median error (resized px)": np.median(errors),
        })

    reference_index = (len(images) - 1) // 2
    homographies_to_reference = [None] * len(images)
    homographies_to_reference[reference_index] = np.eye(3)
    for i in range(reference_index - 1, -1, -1):
        homographies_to_reference[i] = homographies_to_reference[i + 1] @ image_pairs[i].homography
    for i in range(reference_index + 1, len(images)):
        previous_homography = np.linalg.inv(image_pairs[i - 1].homography)
        homographies_to_reference[i] = homographies_to_reference[i - 1] @ previous_homography

    homographies_from_reference = []
    original_homographies = []
    reference_resize_inverse = np.linalg.inv(resize_matrices[reference_index])
    for i, homography in enumerate(homographies_to_reference):
        homographies_to_reference[i] = normalize_homography(homography)
        homographies_from_reference.append(normalize_homography(np.linalg.inv(homography)))
        original_homography = reference_resize_inverse @ homography @ resize_matrices[i]
        original_homographies.append(normalize_homography(original_homography))

    return {
        "image_pairs": image_pairs,
        "image_names": names,
        "reference_name": names[reference_index],
        "reference_index": reference_index,
        "summary": pd.DataFrame(summary_rows).round(3),
        "homographies_to_reference": homographies_to_reference,
        "homographies_from_reference": homographies_from_reference,
        "original_homographies_to_reference": original_homographies,
    }


def check_reference_matches(results, image_indices):
    """Score existing chains against directly matched points from unused image pairs."""
    reference = results["reference_index"]
    pairs = results["image_pairs"]
    images = [pair.source_image for pair in pairs] + [pairs[-1].destination_image]
    names = results["image_names"]
    rows = []
    for index in image_indices:
        if not 0 <= index < len(images) or abs(index - reference) < 2:
            raise ValueError("Choose a valid image at least two steps from the reference.")
        matcher = FeatureMatching(images[index], images[reference])
        matcher.find_homography()
        inliers = matcher.inlier_mask
        source = matcher.source_points[inliers]
        target = matcher.destination_points[inliers]
        chain = results["homographies_to_reference"][index]
        errors = np.linalg.norm(cv2.perspectiveTransform(source, chain) - target, axis=2)
        rows.append({
            "image": names[index],
            "reference": names[reference],
            "chain length": abs(index - reference),
            "direct inliers": int(inliers.sum()),
            "direct fit median (px)": np.median(matcher.reprojection_errors[inliers]),
            "chain median (px)": np.median(errors),
            "chain 90th percentile (px)": np.percentile(errors, 90),
        })
    return pd.DataFrame(rows).round(2)


def show_matched_images(results, max_matches=40):
    for i, matcher in enumerate(results["image_pairs"]):
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(cv2.cvtColor(matcher.draw_matches(max_matches), cv2.COLOR_BGR2RGB))
        ax.set_title(f'{results["image_names"][i]} -> {results["image_names"][i + 1]}')
        ax.axis("off")
        plt.tight_layout()
        plt.show()
        plt.close(fig)
