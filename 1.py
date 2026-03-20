import cv2

in_path = "/Users/lyy/Documents/mylip/doc/demo/cropped.gif"
out_path = "/Users/lyy/Documents/mylip/doc/demo/gray.png"

img = cv2.imread(in_path)  # BGR
if img is None:
    raise FileNotFoundError(f"Cannot read image: {in_path}")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

ok = cv2.imwrite(out_path, gray)  # 保存为 PNG
if not ok:
    raise RuntimeError(f"Failed to write image: {out_path}")