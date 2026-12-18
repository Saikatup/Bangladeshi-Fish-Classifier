# Fish-Classifier
Fine-tuned ResNet-18 that classifies fish images into 11 categories. Early layers are frozen; only the last residual block and a new classifier head are trained, keeping training fast on limited data. Features class-weighted loss, strong augmentation, checkpoint resuming, and evaluation with a confusion matrix and per-class metrics.
