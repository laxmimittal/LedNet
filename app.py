import os, time, tempfile, csv, io
import numpy as np, cv2, onnxruntime as ort
import streamlit as st

VOC_CLASSES = ("aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
               "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
               "train", "tvmonitor")
PALETTE = [tuple(int(v) for v in np.random.RandomState(i).randint(60, 255, 3)) for i in range(len(VOC_CLASSES))]
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "lednet_fp32.onnx")
LIVE = {"top": "", "final": "", "ms": 0.0}          # latest webcam result, written by the video thread

@st.cache_resource
def load_session(path):
    so = ort.SessionOptions(); so.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    size = int(sess.get_inputs()[0].shape[-1])
    return sess, size

def nms_numpy(boxes, scores, thr):
    order = scores.argsort()[::-1]; keep = []
    while order.size:
        i = order[0]; keep.append(i)
        if order.size == 1: break
        r = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[r, 0]); yy1 = np.maximum(boxes[i, 1], boxes[r, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[r, 2]); yy2 = np.minimum(boxes[i, 3], boxes[r, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        a_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a_r = (boxes[r, 2] - boxes[r, 0]) * (boxes[r, 3] - boxes[r, 1])
        order = r[inter / np.maximum(a_i + a_r - inter, 1e-9) <= thr]
    return keep

def detect(sess, size, bgr, conf=0.4, nms_thr=0.5, max_det=100):
    """bgr image of any size -> (boxes in original pixels, scores, class ids, class_max (20,), ms).
    class_max[c] = best score of class c anywhere in the image (even if below the threshold)."""
    h, w = bgr.shape[:2]
    interp = cv2.INTER_AREA if h * w > size * size else cv2.INTER_LINEAR
    x = cv2.resize(bgr, (size, size), interpolation=interp)[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)
    t0 = time.time()
    boxes, scores = sess.run(None, {sess.get_inputs()[0].name: np.ascontiguousarray(x)})
    ms = (time.time() - t0) * 1000
    boxes, scores = np.clip(boxes[0], 0, size), scores[0]
    class_max = scores.max(0)
    idx = np.argwhere(scores > conf)
    if len(idx) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), class_max, ms
    sc = scores[idx[:, 0], idx[:, 1]]
    if len(sc) > 1000:
        top = sc.argsort()[::-1][:1000]; idx, sc = idx[top], sc[top]
    bx, cl = boxes[idx[:, 0]], idx[:, 1]
    keep = []
    for c in np.unique(cl):                                  # class-wise NMS
        m = np.where(cl == c)[0]
        keep += [m[k] for k in nms_numpy(bx[m], sc[m], nms_thr)]
    keep = sorted(keep, key=lambda k: -sc[k])[:max_det]
    bx, sc, cl = bx[keep], sc[keep], cl[keep]
    bx = bx * np.array([w / size, h / size, w / size, h / size], np.float32)
    return bx, sc, cl, class_max, ms

def draw(bgr, boxes, scores, labels):
    out = bgr.copy(); t = max(1, round(0.003 * max(out.shape[:2])))
    for (x1, y1, x2, y2), s, l in zip(boxes, scores, labels):
        col = PALETTE[int(l)][::-1]
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), col, t)
        txt = f"{VOC_CLASSES[int(l)]} {s:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y0 = max(int(y1), th + 4)
        cv2.rectangle(out, (int(x1), y0 - th - 4), (int(x1) + tw + 2, y0), col, -1)
        cv2.putText(out, txt, (int(x1) + 1, y0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out

def summarize(labels, scores, class_max, topk=5):
    """-> (top_line, final_line, per_class_best dict)
    top_line : the topk classes by score, e.g. 'person 0.71   bird 0.05   car 0.03'
    final_line: classes actually detected (above the confidence threshold) with count and best score"""
    best, count = {}, {}
    for l, s in zip(labels, scores):
        l = int(l); best[l] = max(best.get(l, 0.0), float(s)); count[l] = count.get(l, 0) + 1
    order = np.argsort(-class_max)[:topk]
    top_line = "   ".join(f"{VOC_CLASSES[i]} {class_max[i]:.2f}" for i in order)
    if best:
        final = ", ".join(f"{VOC_CLASSES[c]}" + (f" x{count[c]}" if count[c] > 1 else "") + f" ({best[c]:.2f})"
                          for c in sorted(best, key=lambda k: -best[k]))
    else:
        final = "nothing detected above the threshold"
    return top_line, final, best

def show_text_result(top_line, final, ms, n_obj):
    st.markdown("**Class scores:** " + top_line.replace("   ", " &nbsp;|&nbsp; "))
    st.markdown(f"### Final detection: {final}")
    st.caption(f"{n_obj} object box(es) | {ms:.1f} ms model time. Scores are model confidence values (0-1), not calibrated probabilities.")

def main():
    st.set_page_config(page_title="LED-Net detector", layout="wide")
    st.title("LED-Net: lightweight object detection")
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found: {MODEL_PATH}. Keep lednet_fp32.onnx next to app.py."); st.stop()
    sess, size = load_session(MODEL_PATH)
    st.sidebar.header("Settings")
    conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.40, 0.05)
    nms_thr = st.sidebar.slider("NMS IoU threshold", 0.1, 0.9, 0.50, 0.05)
    st.sidebar.caption(f"Model input: {size}x{size} | ONNX Runtime CPU")
    settings = st.session_state.setdefault("live_settings", {})
    settings.update(conf=conf, nms=nms_thr)
    tab_img, tab_vid, tab_cam = st.tabs(["Image", "Video", "Webcam"])

    with tab_img:
        up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"], key="img")
        if up is not None:
            bgr = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
            if bgr is None: st.error("Could not read this image.")
            else:
                b, s, l, cm, ms = detect(sess, size, bgr, conf, nms_thr)
                c1, c2 = st.columns([3, 2])
                c1.image(draw(bgr, b, s, l)[:, :, ::-1], use_container_width=True)
                with c2:
                    top, final, _ = summarize(l, s, cm)
                    show_text_result(top, final, ms, len(s))
                    if len(s): st.table({"class": [VOC_CLASSES[int(i)] for i in l], "confidence": [round(float(v), 3) for v in s]})

    with tab_vid:
        upv = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv", "webm"], key="vid")
        max_frames = st.number_input("Max frames to process (0 = all)", 0, 100000, 300, 50)
        if upv is not None and st.button("Process video"):
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(upv.name)[1]); tmp.write(upv.read()); tmp.close()
            cap = cv2.VideoCapture(tmp.name)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            if max_frames: total = min(total, int(max_frames)) if total else int(max_frames)
            outp = os.path.join(tempfile.gettempdir(), "lednet_annotated.mp4")
            vw = cv2.VideoWriter(outp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
            col_v, col_t = st.columns([3, 2])
            holder, prog = col_v.empty(), col_v.progress(0.0)
            live_top, live_final = col_t.empty(), col_t.empty()
            log, frames_seen, best_by_class, sum_by_class = [], {}, {}, {}
            n, t_all = 0, time.time()
            while True:
                ok, fr = cap.read()
                if not ok or (max_frames and n >= max_frames): break
                b, s, l, cm, ms = detect(sess, size, fr, conf, nms_thr)
                ann = draw(fr, b, s, l); vw.write(ann); n += 1
                top, final, best = summarize(l, s, cm)
                for c, v in best.items():
                    frames_seen[c] = frames_seen.get(c, 0) + 1
                    best_by_class[c] = max(best_by_class.get(c, 0.0), v); sum_by_class[c] = sum_by_class.get(c, 0.0) + v
                log.append((n, top, final))
                if n % 3 == 1 or n == total:
                    holder.image(ann[:, :, ::-1], use_container_width=True)
                    live_top.markdown(f"**Frame {n}** | class scores: " + top.replace("   ", " &nbsp;|&nbsp; "))
                    live_final.markdown(f"### Final detection (this frame): {final}")
                if total: prog.progress(min(1.0, n / total))
            cap.release(); vw.release()
            dt = max(time.time() - t_all, 1e-6)
            st.success(f"Done: {n} frames in {dt:.1f}s ({n/dt:.1f} FPS end-to-end)")
            st.subheader("Video summary")
            if frames_seen:
                rows = sorted(frames_seen, key=lambda c: -frames_seen[c])
                st.table({"class": [VOC_CLASSES[c] for c in rows],
                          "frames detected": [frames_seen[c] for c in rows],
                          "% of frames": [round(100 * frames_seen[c] / max(n, 1), 1) for c in rows],
                          "best score": [round(best_by_class[c], 3) for c in rows],
                          "mean score": [round(sum_by_class[c] / frames_seen[c], 3) for c in rows]})
                main_cls = [c for c in rows if frames_seen[c] / max(n, 1) >= 0.2] or rows[:1]
                st.markdown("### Final detection (video): " + ", ".join(
                    f"{VOC_CLASSES[c]} ({best_by_class[c]:.2f})" for c in main_cls))
                st.caption("Final detection lists the classes seen in at least 20% of the frames (or the most frequent class if none).")
            else:
                st.markdown("### Final detection (video): nothing detected above the threshold")
            buf = io.StringIO(); w = csv.writer(buf); w.writerow(["frame", "top class scores", "final detection"]); w.writerows(log)
            c_a, c_b = st.columns(2)
            with open(outp, "rb") as f:
                c_a.download_button("Download annotated video (mp4)", f.read(), "lednet_annotated.mp4", "video/mp4")
            c_b.download_button("Download text results (csv)", buf.getvalue().encode(), "lednet_video_results.csv", "text/csv")
            with st.expander("Per-frame text results"):
                st.dataframe({"frame": [r[0] for r in log], "top class scores": [r[1] for r in log], "final detection": [r[2] for r in log]})
            st.caption("If the downloaded video does not play in your browser, open it with VLC.")

    with tab_cam:
        mode = st.radio("Mode", ["Live stream (WebRTC)", "Take a snapshot"], horizontal=True)
        if mode.startswith("Live"):
            try:
                import av
                from streamlit_webrtc import webrtc_streamer
            except Exception:
                st.warning("Live mode needs:  pip install streamlit-webrtc av   (then restart the app). Use 'Take a snapshot' meanwhile.")
            else:
                def callback(frame):
                    img = frame.to_ndarray(format="bgr24")
                    b, s, l, cm, ms = detect(sess, size, img, settings.get("conf", 0.4), settings.get("nms", 0.5))
                    top, final, _ = summarize(l, s, cm)
                    LIVE.update(top=top, final=final, ms=ms)
                    out = draw(img, b, s, l)
                    cv2.putText(out, f"{ms:.0f} ms | {len(s)} obj", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    return av.VideoFrame.from_ndarray(out, format="bgr24")
                col_v, col_t = st.columns([3, 2])
                with col_v:
                    ctx = webrtc_streamer(key="lednet-live", video_frame_callback=callback, async_processing=True,
                                          media_stream_constraints={"video": True, "audio": False},
                                          rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
                with col_t:
                    ph_top, ph_final = st.empty(), st.empty()
                    st.caption("Click START and allow camera access. The text updates live and follows the sliders. "
                               "Works when the app runs on the same computer as your camera (http://localhost).")
                while ctx.state.playing:
                    ph_top.markdown("**Class scores:** " + LIVE["top"].replace("   ", " &nbsp;|&nbsp; "))
                    ph_final.markdown(f"### Final detection: {LIVE['final'] or '...'}")
                    time.sleep(0.4)
        else:
            shot = st.camera_input("Take a picture")
            if shot is not None:
                bgr = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                b, s, l, cm, ms = detect(sess, size, bgr, conf, nms_thr)
                c1, c2 = st.columns([3, 2])
                c1.image(draw(bgr, b, s, l)[:, :, ::-1], use_container_width=True)
                with c2:
                    top, final, _ = summarize(l, s, cm)
                    show_text_result(top, final, ms, len(s))

if __name__ == "__main__":
    main()