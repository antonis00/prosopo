"""Run the detector on an image, a video file or a webcam.

uv run prosopo-predict --ckpt best.ckpt --image face.jpg --out annotated.jpg
uv run prosopo-predict --ckpt best.ckpt --video clip.mp4 --out annotated.mp4
uv run prosopo-predict --ckpt best.ckpt --webcam 0
"""

from __future__ import annotations

import argparse
import json
import re

import cv2

from prosopo.inference import Predictor, TemporalSmoother, draw


def gui_available() -> bool:
    """True if this OpenCV build has a HighGUI backend (``opencv-python-headless``, the declared
    dependency, has none, and ``imshow`` / ``destroyAllWindows`` raise ``cv2.error``)."""
    m = re.search(r"GUI:\s*(\S+)", cv2.getBuildInformation())
    return m is not None and m.group(1).upper() != "NONE"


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
        help="EMA factor on each tracked face's probabilities for video/webcam (0 = off)",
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

    show = args.webcam is not None
    if show and not gui_available():
        if not args.out:
            raise SystemExit(
                "This OpenCV build has no GUI (opencv-python-headless), so the webcam preview "
                "cannot be shown. Pass --out to record the annotated stream instead (stop with "
                "Ctrl-C), or install opencv-python for a preview window."
            )
        show = False
    cap = cv2.VideoCapture(args.video if args.video else args.webcam)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.video if args.video else f'webcam {args.webcam}'}")
    writer = None
    smoother = TemporalSmoother(predictor.class_names, args.smooth) if args.smooth > 0 else None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            preds = predictor.predict(frame)
            if smoother is not None:
                preds = smoother(preds)
            vis = draw(frame, preds)
            if args.out:
                if writer is None:
                    h, w = vis.shape[:2]
                    fps = cap.get(cv2.CAP_PROP_FPS) or 25
                    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
                    writer = cv2.VideoWriter(args.out, fourcc, fps, (w, h))
                writer.write(vis)
            if show:
                cv2.imshow("prosopo", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
