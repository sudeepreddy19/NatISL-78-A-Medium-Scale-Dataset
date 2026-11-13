from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image


VIDEO_PATH = Path(r"C:\Users\sudee\Desktop\Dataset\person1\brother\20260222_110523.mp4")
OUT_DIR = Path(r"C:\Users\sudee\Desktop\visualization_frames")

N_FRAMES = 6
IMG_SIZE = 224


def build_mediapipe():
    return mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def build_efficientnet_backbone(device):
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    model = models.efficientnet_b0(weights=weights)

    feature_extractor = model.features
    feature_extractor.eval()
    feature_extractor.to(device)

    return feature_extractor


def get_transform():
    return T.Compose([
        T.ToPILImage(),
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def sample_frames(video_path, n_frames):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Video has no frames: {video_path}")

    indices = np.linspace(0, total_frames - 1, n_frames, dtype=int)
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()

        if not ok:
            continue

        frames.append((idx, frame))

    cap.release()
    return frames


def mediapipe_landmark_image(frame_bgr, holistic):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False

    result = holistic.process(rgb)

    skeleton = np.zeros_like(frame_bgr)

    drawing = mp.solutions.drawing_utils
    styles = mp.solutions.drawing_styles
    holistic_module = mp.solutions.holistic

    if result.pose_landmarks:
        drawing.draw_landmarks(
            skeleton,
            result.pose_landmarks,
            holistic_module.POSE_CONNECTIONS,
            landmark_drawing_spec=styles.get_default_pose_landmarks_style(),
        )

    if result.left_hand_landmarks:
        drawing.draw_landmarks(
            skeleton,
            result.left_hand_landmarks,
            holistic_module.HAND_CONNECTIONS,
            landmark_drawing_spec=styles.get_default_hand_landmarks_style(),
            connection_drawing_spec=styles.get_default_hand_connections_style(),
        )

    if result.right_hand_landmarks:
        drawing.draw_landmarks(
            skeleton,
            result.right_hand_landmarks,
            holistic_module.HAND_CONNECTIONS,
            landmark_drawing_spec=styles.get_default_hand_landmarks_style(),
            connection_drawing_spec=styles.get_default_hand_connections_style(),
        )

    fused = cv2.addWeighted(frame_bgr, 0.70, skeleton, 0.90, 0.0)

    return skeleton, fused


def efficientnet_heatmap(fused_bgr, feature_extractor, transform, device):
    fused_rgb = cv2.cvtColor(fused_bgr, cv2.COLOR_BGR2RGB)
    tensor = transform(fused_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        feature_map = feature_extractor(tensor)

    activation = feature_map.mean(dim=1).squeeze().cpu().numpy()

    activation = activation - activation.min()
    activation = activation / (activation.max() + 1e-8)
    activation = (activation * 255).astype(np.uint8)

    heatmap = cv2.resize(activation, (fused_bgr.shape[1], fused_bgr.shape[0]))
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(fused_bgr, 0.65, heatmap, 0.35, 0.0)

    return heatmap, overlay


def add_title(image, title):
    image = image.copy()

    bar_height = 48
    bar = np.full((bar_height, image.shape[1], 3), 255, dtype=np.uint8)

    cv2.putText(
        bar,
        title,
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )

    return np.vstack([bar, image])


def make_panel(original, skeleton, fused, heatmap_overlay):
    h, w = original.shape[:2]

    skeleton = cv2.resize(skeleton, (w, h))
    fused = cv2.resize(fused, (w, h))
    heatmap_overlay = cv2.resize(heatmap_overlay, (w, h))

    original_t = add_title(original, "Original Frame")
    skeleton_t = add_title(skeleton, "MediaPipe Landmarks")
    fused_t = add_title(fused, "Frame + Landmarks")
    heatmap_t = add_title(heatmap_overlay, "EfficientNet Activation Heatmap")

    top = np.hstack([original_t, skeleton_t])
    bottom = np.hstack([fused_t, heatmap_t])

    panel = np.vstack([top, bottom])

    return panel


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    holistic = build_mediapipe()
    efficientnet_features = build_efficientnet_backbone(device)
    transform = get_transform()

    frames = sample_frames(VIDEO_PATH, N_FRAMES)

    print(f"Video: {VIDEO_PATH}")
    print(f"Frames sampled: {len(frames)}")
    print(f"Output: {OUT_DIR}")
    print(f"Device: {device}")

    try:
        for i, (frame_index, frame_bgr) in enumerate(frames, start=1):
            skeleton, fused = mediapipe_landmark_image(frame_bgr, holistic)

            heatmap, heatmap_overlay = efficientnet_heatmap(
                fused,
                efficientnet_features,
                transform,
                device,
            )

            cv2.imwrite(
                str(OUT_DIR / f"frame_{i:02d}_original.jpg"),
                frame_bgr,
            )

            cv2.imwrite(
                str(OUT_DIR / f"frame_{i:02d}_mediapipe_landmarks.jpg"),
                skeleton,
            )

            cv2.imwrite(
                str(OUT_DIR / f"frame_{i:02d}_fused.jpg"),
                fused,
            )

            cv2.imwrite(
                str(OUT_DIR / f"frame_{i:02d}_efficientnet_heatmap.jpg"),
                heatmap_overlay,
            )

            panel = make_panel(
                frame_bgr,
                skeleton,
                fused,
                heatmap_overlay,
            )

            cv2.imwrite(
                str(OUT_DIR / f"frame_{i:02d}_panel.jpg"),
                panel,
            )

            print(f"Saved frame {i}: original video frame index {frame_index}")

    finally:
        holistic.close()

    print("Done")


if __name__ == "__main__":
    main()