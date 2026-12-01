"""Embed the model-generated PNG losslessly; does not draw or modify artwork."""
from pathlib import Path
import io
import fitz
from PIL import Image

root = Path(__file__).resolve().parent
source = root / 'framework_final.png'
im = Image.open(source).convert('RGB')
width, height = im.size
doc = fitz.open()
page_width = 180 / 25.4 * 72
page = doc.new_page(width=page_width, height=page_width * height / width)
page.insert_image(page.rect, filename=str(source))
destination = root / 'framework_final.pdf'
doc.save(destination, deflate=True)
doc.close()
check = fitz.open(destination)
xref = check[0].get_images()[0][0]
embedded = Image.open(io.BytesIO(check.extract_image(xref)['image'])).convert('RGB')
assert embedded.size == im.size and embedded.tobytes() == im.tobytes()
print(f'Lossless PDF verified: {width}x{height} source pixels, 180 mm page width.')
