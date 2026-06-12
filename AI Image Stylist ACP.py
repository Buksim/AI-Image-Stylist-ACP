from diffusers import StableDiffusionPipeline
from PIL import Image, ImageEnhance, ImageFilter
import torch

# =========================
# LOAD STABLE DIFFUSION
# =========================

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
)

# =========================
# THEME PROMPT
# =========================

prompt = (
    "A futuristic cyberpunk city at night, "
    "glowing neon lights, flying cars, "
    "highly detailed digital art"
)

# =========================
# GENERATE IMAGE
# =========================

image = pipe(prompt).images[0]

image.save("generated_image.png")

# =========================
# POST-PROCESSING
# =========================

enhancer = ImageEnhance.Contrast(image)
image = enhancer.enhance(1.5)

enhancer = ImageEnhance.Color(image)
image = enhancer.enhance(1.3)

image = image.filter(ImageFilter.SHARPEN)

# =========================
# SAVE FINAL IMAGE
# =========================

image.save("enhanced_image.png")

print("✅ Image Generated!")
print("✅ Enhanced Image Saved!")