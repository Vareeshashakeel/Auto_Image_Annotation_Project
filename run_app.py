import gradio as gr
from pathlib import Path
from app.utils import read_image_bgr, save_image_bgr, ensure_dirs
from app.detector import get_model, detect_on_image
from app.draw import draw_boxes
from app.xml_writer import write_pascal_voc
import time
import zipfile

BASE = Path.cwd() / "auto_image_annotation_project"
# If running in Colab our working dir will be /content; adjust:
if not BASE.exists():
    # attempt Drive path
    BASE = Path("/content/drive/MyDrive/auto_image_annotation_project")

ensure_dirs(BASE)

MODEL_PATH = str(BASE / "models" / "yolov8n.pt")

def process_single(image_path, conf, gen_xml, thickness, label_inside):
    try:
        img_bgr = read_image_bgr(image_path)
        # load model if needed
        model = get_model(MODEL_PATH)
        dets = detect_on_image(img_bgr, conf=conf)
        annotated = draw_boxes(img_bgr, dets, thickness=int(thickness), label_inside=label_inside)
        stem = Path(image_path).stem
        out_img = BASE / "outputs" / "images" / f"{stem}_annotated.jpg"
        save_image_bgr(out_img, annotated)
        xml_path = ""
        if gen_xml and dets:
            xml_path = BASE / "outputs" / "annotations" / f"{stem}.xml"
            write_pascal_voc(image_path, dets, str(xml_path))
        # prepare description
        classes = sorted(list(set([d['class_name'] for d in dets]))) if dets else []
        stats = f"Found {len(dets)} objects. Classes: {', '.join(classes) if classes else 'None'}"
        return annotated[:,:,::-1], stats, str(out_img), str(xml_path) if xml_path else ""
    except Exception as e:
        return None, f"Error: {e}", "", ""

def process_batch(files, conf, gen_xml, thickness, label_inside):
    # files: list of local file paths (gradio gives temp paths)
    processed = []
    for f in files:
        annotated, stats, out_img, xml_path = process_single(f, conf, gen_xml, thickness, label_inside)
        processed.append({"annotated": out_img, "xml": xml_path})
    # create zip
    ts = int(time.time())
    zip_path = BASE / "outputs" / f"batch_outputs_{ts}.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in processed:
            if p['annotated']:
                zf.write(p['annotated'], arcname=Path(p['annotated']).name)
            if p['xml']:
                zf.write(p['xml'], arcname=Path(p['xml']).name)
    return str(zip_path), f"Processed {len(processed)} images. Download: {str(zip_path)}"

def build_ui():
    title = "Automatic Image Annotation — YOLOv8 + Pascal VOC"
    with gr.Blocks() as demo:
        gr.Markdown("# 🖼️ Automatic Image Annotation")
        with gr.Row():
            with gr.Column():
                # FIXED LINE: Changed type="file" to type="filepath"
                inp = gr.File(label="Upload image(s)", file_count="multiple", type="filepath")
                conf = gr.Slider(0.05, 0.95, value=0.25, step=0.01, label="Confidence")
                thickness = gr.Slider(1, 8, value=2, step=1, label="Box thickness")
                label_inside = gr.Checkbox(value=True, label="Draw label inside box")
                gen_xml = gr.Checkbox(value=True, label="Generate Pascal VOC XML")
                b_run = gr.Button("Process")
                gr.Markdown("Try sample images below (auto-created).")
            with gr.Column():
                out_img = gr.Image(label="Annotated", type="numpy")
                out_txt = gr.Textbox(label="Details", lines=6)
                dl_img = gr.File(label="Download Image", visible=False)
                dl_xml = gr.File(label="Download XML", visible=False)
                dl_zip = gr.File(label="Download ZIP (batch)", visible=False)

        def _on_run(files, conf_val, gen_xml_val, thickness_val, label_inside_val):
            if not files:
                return None, "No files uploaded", None, None, None
            # Gradio provides list of tempfile objects (or paths). Normalize to paths:
            local_paths = []
            for f in files:
                try:
                    local_paths.append(f.name)
                except Exception:
                    local_paths.append(str(f))
            if len(local_paths) == 1:
                annotated, stats, out_img_path, xml_path = process_single(local_paths[0], conf_val, gen_xml_val, thickness_val, label_inside_val)
                return annotated, stats, out_img_path if out_img_path else None, xml_path if xml_path else None, None
            else:
                zip_path, msg = process_batch(local_paths, conf_val, gen_xml_val, thickness_val, label_inside_val)
                return None, msg, None, None, zip_path

        b_run.click(_on_run, inputs=[inp, conf, gen_xml, thickness, label_inside], outputs=[out_img, out_txt, dl_img, dl_xml, dl_zip])
        return demo

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(share=True)
