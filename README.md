# ReCal
Official implementation of ReCal: Preserving Concept Semantics for Explaining CLIP Zero-Shot Predictions.


## 1. Environment Setup

Run the following commands in PowerShell:

```powershell
# Create and activate the environment
conda create -n recal python=3.10.22 setuptools=69.5.1 pip -y
conda activate recal

# Install PyTorch with CUDA 12.1
python -m pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 torchaudio==2.3.1+cu121 --index-url https://download.pytorch.org/whl/cu121

# Install the remaining dependencies
python -m pip install numpy==1.26.4 matplotlib==3.8.2 pillow==12.2.0 tqdm==4.67.3 openai-clip==1.0.1 open-clip-torch==3.2.0 timm==1.0.26 ftfy==6.3.1 regex==2026.4.4 huggingface-hub==1.10.1 click==8.5.0 typer==0.27.3 datasets==5.0.1

# Check the environment
python -m pip check
python -c "import torch, torchvision, clip, open_clip; print('torch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

## 2. Data Preparation

Prepare the raw datasets, enter the project directory, and set the dataset paths. Replace the example paths with your actual locations:

```powershell
cd "xxxx\ReCal"
$CUB = "xxxx\CUB_200_2011"
$ImageNet = "xxxx\imagenet100"
$CIFAR = "xxxx\cifar100"
```

The raw dataset directories should contain the following files and folders:

```text
CUB_200_2011/
  images/                  
  images.txt
  image_class_labels.txt
  train_test_split.txt
  attributes/image_attribute_labels.txt
  segmentations/          

imagenet100/
  train.X1/nXXXXXXXX/*.JPEG 
  train.X2/nXXXXXXXX/*.JPEG
  train.X3/nXXXXXXXX/*.JPEG
  val.X/nXXXXXXXX/*.JPEG

cifar100/
  cifar-100-python/
    train
    test
    meta
```

For dataset download instructions, see **Option B: Generate from Raw Images → Step 1** in the [official EZPC repository](https://github.com/oonat/ezpc). Use the official CUB dataset with all 11,788 images and annotations, and the official Python version of CIFAR-100. For ImageNet-100, use the 100 classes listed in `configs/imagenet100_labels.json`, with 1,300 training images and 50 validation images per class.

Generate image embeddings, text embeddings, and response stability weights for each dataset:

```powershell
python data_preparation/prepare_embeddings.py --dataset cub --raw-root "$CUB" --output "cache/cub"
python data_preparation/prepare_embeddings.py --dataset imagenet100 --raw-root "$ImageNet" --output "cache/imagenet100"
python data_preparation/prepare_embeddings.py --dataset cifar100 --raw-root "$CIFAR" --output "cache/cifar100"
```

Training reads the locally saved embeddings from `cache/`. The `configs/` directory provides class names, complete concept vocabularies, fixed 80/20 class partitions, 512 training anchors per dataset, the CUB attribute mapping, and fixed example image IDs. CUB, ImageNet-100, and CIFAR-100 use 5,077, 4,751, and 5,277 concepts, respectively. The text prompt is `a photo of {c}`.

## 3. Model Training
```powershell
python train.py --dataset cub --cache "cache/cub" --output "checkpoints/cub"
python train.py --dataset imagenet100 --cache "cache/imagenet100" --output "checkpoints/imagenet100"
python train.py --dataset cifar100 --cache "cache/cifar100" --output "checkpoints/cifar100"
```
Training uses full-batch Adam for 10,000 epochs with a learning rate of 0.01. For CUB, λ=5 and β=0.001; for ImageNet-100 and CIFAR-100, λ=1 and β=0.0001. Stage II starts from g=1 with η=0 and runs for up to 2,000 projected gradient iterations, subject to g≥0.0001 and a mean weight of 1. The fixed class partitions follow the EZPC setting of 80% seen and 20% unseen classes and are not regenerated with the training seed.

## 4. Experiments

The following experiments evaluate trained models or generate visual explanations. In the backbone comparison experiment, `--train` trains a model for the selected backbone before evaluation.

### 1. Classification Performance

Compare classification performance across methods and use ablation evaluations to examine the roles of response preservation and contribution calibration.

```powershell
python experiments/evaluate_classification.py --cache "cache/cub" --output "results/classification/cub"
python experiments/evaluate_classification.py --cache "cache/imagenet100" --output "results/classification/imagenet100"
python experiments/evaluate_classification.py --cache "cache/cifar100" --output "results/classification/cifar100"
```

### 2. Concept Activation Evaluation Using Ground-Truth Attributes

Evaluate the alignment between concept activations and annotated visual attributes using the CUB attribute labels.

```powershell
python experiments/evaluate_attributes.py --cache "cache/cub" --raw-root "$CUB" --output "results/attribute_alignment/cub"
```

### 3. Performance Across Different Backbones

Compare classification performance across CLIP backbones. RN50 reuses the model trained above; ViT-B/32 and ViT-L/14 require separate embeddings and model training.

```powershell
python data_preparation/prepare_embeddings.py --dataset imagenet100 --backbone "ViT-B/32" --raw-root "$ImageNet" --output "cache/imagenet100_vit_b32"
python data_preparation/prepare_embeddings.py --dataset imagenet100 --backbone "ViT-L/14" --raw-root "$ImageNet" --output "cache/imagenet100_vit_l14"

python experiments/backbone_comparison.py --cache "cache/imagenet100" --output "results/backbone_comparison/imagenet100/rn50"
python experiments/backbone_comparison.py --cache "cache/imagenet100_vit_b32" --train --output "results/backbone_comparison/imagenet100/vit_b32"
python experiments/backbone_comparison.py --cache "cache/imagenet100_vit_l14" --train --output "results/backbone_comparison/imagenet100/vit_l14"
```

For runs with `--train`, checkpoints are saved in the `checkpoints/` subdirectory of the corresponding output directory. To evaluate an already trained model, omit `--train` and use `--checkpoints` to specify its checkpoint directory.

### 4. Inference Efficiency Analysis

Compare prediction-head latency and inference latency including image encoding to assess computational overhead. Timings depend on the hardware; avoid running other GPU tasks during measurement.

```powershell
python experiments/benchmark_inference.py --cache "cache/imagenet100" --raw-root "$ImageNet" --output "results/inference_efficiency/imagenet100"
```

### 5. Concept–Region Alignment (metrics)

Use the CUB foreground segmentation masks to evaluate the spatial alignment of positive and negative concept responses with the bird foreground.

```powershell
python experiments/region_alignment.py --mode metrics --cache "cache/cub" --raw-root "$CUB" --output "results/region_alignment/cub"
```

### 6. Concept-Based Image Retrieval

Retrieve images with high activations for a query concept and compare how well the EZPC and ReCal results match the concept description.

```powershell
python experiments/interpretability_experiments.py --figure retrieval --cache "cache/imagenet100" --raw-root "$ImageNet" --output "figures/concept_retrieval/imagenet100"
python experiments/interpretability_experiments.py --figure retrieval --cache "cache/cifar100" --raw-root "$CIFAR" --output "figures/concept_retrieval/cifar100"
```

### 7. Image-Level Concept Contributions

Display the concepts that contribute most strongly to an individual image prediction to illustrate the evidence underlying the prediction.

```powershell
python experiments/interpretability_experiments.py --figure contributions --cache "cache/cub" --output "figures/image_explanations/cub"
python experiments/interpretability_experiments.py --figure contributions --cache "cache/imagenet100" --output "figures/image_explanations/imagenet100"
python experiments/interpretability_experiments.py --figure contributions --cache "cache/cifar100" --output "figures/image_explanations/cifar100"
```

### 8. Class-Level Concept Explanations

Aggregate concept activations across images of the same class and compare the shared visual characteristics identified by EZPC and ReCal.

```powershell
python experiments/interpretability_experiments.py --figure classes --cache "cache/cub" --output "figures/class_explanations/cub"
python experiments/interpretability_experiments.py --figure classes --cache "cache/imagenet100" --output "figures/class_explanations/imagenet100"
python experiments/interpretability_experiments.py --figure classes --cache "cache/cifar100" --output "figures/class_explanations/cifar100"
```

### 9. Concept–Region Alignment (figure)

Visualize positive and negative concept response maps to compare concept–region alignment across CLIP, EZPC, and ReCal.

```powershell
python experiments/region_alignment.py --mode figure --cache "cache/cub" --raw-root "$CUB" --output "figures/region_alignment/cub"
```

`--output` specifies the result directory, which is created automatically. Use `--checkpoints` to specify a custom model checkpoint directory.

## 5. Project Structure

```text
train.py                    # Main training entry point
configs/                    # Vocabularies, classes, partitions, anchors, mappings, and fixed examples
src/                        # Model losses, calibration, raw data readers, and shared utilities
data_preparation/           # Generate local embeddings from raw datasets
experiments/                # Evaluation and interpretability experiments
third_party/ezpc/           # Bundled EZPC core implementation and license
```
