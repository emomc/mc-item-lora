# Kaleidoscope Cookery Texture Audit

Audit date: 2026-10-29.
Source commit: `2f4e386ce23f49a385ddf003c67fc6415c55417a`.
Repository: https://github.com/KaleidoscopeMods/KaleidoscopeCookery

## Scope

Inspected `src/main/resources/assets/kaleidoscope_cookery/textures/item`.
No files were added to the training dataset and no training was started.
The source checkout was not changed.

## Local Findings

| Native size | PNG files | Treatment |
| --- | ---: | --- |
| 16x16 | 172 | Static candidates; review visually and deduplicate |
| 32x32 | 1 | Exclude: `fruit_basket_full.png` is a 3D-model UV atlas |
| 16x144 | 2 | Animated strips, not square item icons |
| Total | 175 | Not 175 ready-to-train samples |

- All 175 images contain transparency.
- `raw_dough_0.png` and `raw_dough_1.png` have identical decoded RGBA pixels.
- Deduplicating the 172 static 16x16 candidates leaves 171 candidates.
- `mystery_tea.png` and `suspicious_stir_fry.png` contain nine 16x16 frames each.
  Their `.png.mcmeta` files set frame times of 2 and 3, respectively.
  Extract representative frames, rather than stretching each strip into a square.
  Avoid treating nearly identical frames as independent training/validation items.
- `fruit_basket_full.png` is referenced by an item model with explicit 3D
  `elements`, `texture_size = [32, 32]`, and face UV coordinates.
- Most samples are food, drinks, ingredients, and kitchen-related objects.
  This is a focused style dataset, not broad coverage of all Minecraft items.
- English and Chinese language JSON files can help label registered items.
  Filenames are useful starting labels, not complete verified captions.

## Training Recommendation

Use a curated subset for a cooking-item style LoRA, not for training an SDXL
base model from random weights. Keep GUI textures, block surfaces, model UV
atlases, particles, and unprocessed animation strips out of the icon dataset.

Keep native pixel dimensions separate from the SDXL training canvas:

- Preserve original 16x16 artwork.
- For an SDXL trial, enlarge with nearest-neighbor interpolation to a
  model-appropriate canvas; 512x512 is a possible memory-conscious experiment,
  while the SDXL reference image size is 1024x1024.
- This does not create new detail. Upscaling a 16x16 source to 64x64 still
  supplies only 16x16 source detail, not native 64x64 artwork.
- Choose an explicit background-compositing policy for transparent PNGs.
  Ordinary RGB SDXL training does not itself teach an alpha output channel.
- Review captions and reserve a validation subset grouped by item family.
- No actual training compatibility, memory usage, or output quality has been
  verified in this audit.

Reference:
https://huggingface.co/docs/diffusers/v0.32.2/en/api/pipelines/stable_diffusion/stable_diffusion_xl

## Attribution And Licensing

Textures: Copyright (c) 2025, Kaleidoscope Official Production Team.
Asset license: CC BY-NC-SA 4.0, not the source code's BSD 3-Clause license.

Source license:
https://github.com/KaleidoscopeMods/KaleidoscopeCookery/blob/2f4e386ce23f49a385ddf003c67fc6415c55417a/LICENSE-ASSETS

Full license:
https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode

The accompanying preview only selects examples, crops the first frame of the
two animation strips, enlarges with nearest-neighbor interpolation, composites
on a checkerboard for visibility, and adds labels. It is an attributed,
noncommercial inspection preview of CC BY-NC-SA 4.0 assets, not new original
artwork and not an endorsed project product.

When relying on the CC license, observe attribution, NonCommercial, and
applicable ShareAlike obligations. AI training and model/output licensing are
fact- and jurisdiction-dependent; do not assume every trained weight or output
is automatically an adaptation, or automatically free of restrictions.
Seek separate permission or legal review before commercial deployment.

CC's AI-specific guidance:
https://creativecommons.org/wp-content/uploads/2025/05/Using-CC-licensed-Works-for-AI-Training.pdf
