# Kaleidoscope Cookery Native 16x16 Item Dataset

Copyright (c) 2025, Kaleidoscope Official Production Team.

Source: https://github.com/KaleidoscopeMods/KaleidoscopeCookery

Commit: `2f4e386ce23f49a385ddf003c67fc6415c55417a`.

Asset license: CC BY-NC-SA 4.0. See LICENSE-ASSETS.txt and https://creativecommons.org/licenses/by-nc-sa/4.0/.

Preparation: selected static native 16x16 item icons, removed duplicate RGBA pixels, excluded the UV atlas and animation strips, kept original PNGs in rgba/, composited white-background RGB copies in rgb/, and added captions using source item names or filename/state labels. No resampling or new image detail was introduced.

RGB captions describe a white background, not transparency. Standard RGB diffusion training does not provide an alpha output channel. Review captions before training. No endorsement is implied.

This staging set is for local noncommercial experimentation. Retain attribution and applicable license obligations. Model/output licensing is not determined by this preparation script.

Training has not started. Current Kohya SDXL U-Net shape tests reject a native 16x16 training canvas. Choose a compatible model/canvas explicitly before connecting this staging set to a trainer.
