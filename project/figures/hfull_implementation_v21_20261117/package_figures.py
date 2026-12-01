"""Lossless packaging only; does not draw or retouch images."""
from pathlib import Path
import shutil, json, io, hashlib, datetime
from PIL import Image
import fitz

HERE=Path(__file__).resolve().parent
combined=fitz.open()
dimensions={}
for src,dst in [('main_draft.png','implementation_main'),('details_draft.png','implementation_modules')]:
    image_path=HERE/(dst+'.png')
    shutil.copyfile(HERE/src,image_path)
    im=Image.open(image_path).convert('RGB')
    width,height=im.size
    dimensions[dst]=[width,height]
    # A wide page supports reading the implementation-level typography.
    pdf=fitz.open()
    page_width=280/25.4*72
    page=pdf.new_page(width=page_width,height=page_width*height/width)
    page.insert_image(page.rect,filename=str(image_path))
    pdf.save(HERE/(dst+'.pdf'),deflate=True)
    combined.insert_pdf(pdf)
    pdf.close()
    check=fitz.open(HERE/(dst+'.pdf'))
    recovered=Image.open(io.BytesIO(check.extract_image(check[0].get_images()[0][0])['image'])).convert('RGB')
    assert recovered.size==im.size and recovered.tobytes()==im.tobytes()
    check.close()
combined.save(HERE/'implementation_complete.pdf',deflate=True)
combined.close()
reference=HERE.parent/'framework_hfull_layout_v20_20261117/style_fragments.png'
provenance=dict(version='v21',completed_at=datetime.datetime.now().astimezone().isoformat(),
    purpose='Additional code-faithful implementation diagrams; v20 conceptual diagram preserved',
    source_run='project/runs/daily_history_refinement_20261116_v7',
    model_requested='gpt-image-2.6-sunburst',size_requested='1536x1024',quality='high',
    skill='/home/liying/.codex/skills/codexzh-image/SKILL.md',
    style_reference=str(reference),reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
    calls=[dict(prompt='prompt_main.txt',output='main_draft.png'),dict(prompt='prompt_details.txt',output='details_draft.png')],
    drawing_method='Image-model artwork; code used for shape audit and lossless PDF packaging only',
    image_postprocessing='None; final PNGs are byte-identical to accepted model outputs',
    dimensions=dimensions,pdf_raster=True,pdf_embedded_pixels_verified=True,
    visual_review=dict(actual_forward_path=True,interpolation_before_E2L=True,
        residual_before_alignment=True,full_query_sum=True,separate_history_encoders=True,
        H_FULL_dimensions=True,neutral_adapter_present=True,neighbor_pooled_history=True,
        standard_transformer_activation_ReLU=True,zero_init_layers_marked=True,
        source_specific_layer_shapes=True),
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.iterdir() if p.is_file() and p.name!='provenance.json'})
(HERE/'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(dimensions=dimensions,pdf_pages=2,pixel_identity=True),indent=2))
