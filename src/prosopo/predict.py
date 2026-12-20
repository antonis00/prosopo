"""Run the detector on an image, a video file or a webcam.

uv run prosopo-predict --ckpt best.ckpt --image face.jpg --out annotated.jpg
uv run prosopo-predict --ckpt best.ckpt --video clip.mp4 --out annotated.mp4
uv run prosopo-predict --ckpt best.ckpt --webcam 0
"""

from __future__ import annotations

import argparse
import json

import cv2

from prosopo.inference import Predictor, draw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image")
    src.add_argument("--video")
    src.add_argument("--webcam", type=int)
    ap.add_argument("--out", default=None, help="annotated image or video path")
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--smooth",
        type=float,
        default=0.6,
        help="EMA factor on per-frame probabilities for video (0 = off)",
    )
    args = ap.parse_args()

    predictor = Predictor(args.ckpt, device=args.device)

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"Cannot read {args.image}")
        preds = predictor.predict(img)
        print(json.dumps([p.to_dict() for p in preds], indent=2))
        if args.out:
            cv2.imwrite(args.out, draw(img, preds))
        return

    cap = cv2.VideoCapture(args.video if args.video else args.webcam)
    writer = None
    smoothed = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        preds = predictor.predict(frame)
        if preds and args.smooth > 0:
            # Simple temporal smoothing of the largest face's sentiment score for stable display.
            s = preds[0].sentiment_score
            smoothed = s if smoothed is None else args.smooth * smoothed + (1 - args.smooth) * s
            preds[0].sentiment_score = smoothed
        vis = draw(frame, preds)
        if args.out:
            if writer is None:
                h, w = vis.shape[:2]
                fps = cap.get(cv2.CAP_PROP_FPS) or 25
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(vis)
        if args.webcam is not None:
            cv2.imshow("prosopo", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
