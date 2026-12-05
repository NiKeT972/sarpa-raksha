# Venom bite-mark — model comparison

Test set: 58 images (NonVenomous=15, Venomous=43)

| Model | Acc | Macro-F1 | V recall | NV recall | V prec | NV prec |
|---|---|---|---|---|---|---|
| LBP+SVM | 0.741 | 0.426 | 1.000 | 0.000 | 0.741 | 0.000 |
| EfficientNetV2-S | 0.897 | 0.865 | 0.930 | 0.800 | 0.930 | 0.800 |
| YOLOv11n-cls | 0.845 | 0.783 | 0.930 | 0.600 | 0.870 | 0.750 |
