# usage: python qr_video.py data.jsonl field1 field2 out [chars_per_qr=500] [qrs_per_screen=8] [seconds_per_screen=2]
import json, sys, cv2, numpy as np, qrcode
from qrcode.constants import ERROR_CORRECT_L
src, k1, k2, out = sys.argv[1:5]
limit = int(sys.argv[5]) if len(sys.argv) > 5 else 500
per = int(sys.argv[6]) if len(sys.argv) > 6 else 8
secs = float(sys.argv[7]) if len(sys.argv) > 7 else 2
W, H, FPS = 1920, 1080, 10

chunks, toks, size = [], [], 0
for line in open(src, encoding="utf-8"):
    if not line.strip(): continue
    d = json.loads(line); a, b = str(d[k1]).upper(), str(d[k2]).upper()
    if toks and size + len(a) + len(b) + 2 > limit: chunks.append(toks); toks, size = [], 0
    toks += [a, b]; size += len(a) + len(b) + 2
if toks: chunks.append(toks)
T = len(chunks)

def qr_img(i, toks, px):
    q = qrcode.QRCode(error_correction=ERROR_CORRECT_L, box_size=1, border=4)
    q.add_data(f"{i:05d}/{T:05d} " + " ".join(toks)); q.make(fit=True)
    m = np.array(q.get_matrix(), dtype=np.uint8)
    m = (1 - m) * 255
    s = max(1, px // len(m))                       # whole pixels per module -> crisp
    return np.kron(m, np.ones((s, s), np.uint8))

cols = 4 if per > 6 else 3
rows = -(-per // cols)
cw, ch = W // cols, H // rows
vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for s0 in range(0, T, per):
    f = np.full((H, W), 255, np.uint8)
    for j, i in enumerate(range(s0, min(s0 + per, T))):
        im = qr_img(i + 1, chunks[i], min(cw, ch) - 10)
        y, x = (j // cols) * ch + (ch - im.shape[0]) // 2, (j % cols) * cw + (cw - im.shape[1]) // 2
        f[y:y+im.shape[0], x:x+im.shape[1]] = im
    f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
    for _ in range(int(secs * FPS)): vw.write(f)
vw.release()
print(T, "QR codes,", -(-T // per), "screens ->", out)
