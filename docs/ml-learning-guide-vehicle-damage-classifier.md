# Machine Learning Deep Dive: Vehicle Damage Classification

> **Learner Profile:** Senior Software Engineer (6 years), no ML experience
> **Goal:** Build & deploy a multi-class image classifier to Browser, Mobile, and Desktop
> **Use Case:** Vehicle Damage Type Classification (dent, scratch, crack, shatter, broken glass, etc.)

---

## Table of Contents

1. [ML Fundamentals - The Mental Model](#1-ml-fundamentals---the-mental-model)
2. [Neural Networks Deep Dive](#2-neural-networks-deep-dive)
3. [Image Classification Architectures](#3-image-classification-architectures)
4. [Model Comparison & Selection](#4-model-comparison--selection)
5. [Building the Model](#5-building-the-model)
6. [Training Deep Dive](#6-training-deep-dive)
7. [Deployment to All Platforms](#7-deployment-to-all-platforms)
8. [Hands-On Project](#8-hands-on-project)

---

# 1. ML Fundamentals - The Mental Model

## 1.1 What is Machine Learning, Really?

As a software engineer, you write explicit rules:

```python
# Traditional Programming
def classify_damage(image):
    if image.has_circular_indent:
        return "dent"
    elif image.has_linear_mark:
        return "scratch"
    # ... 1000 more rules?
```

**The problem:** You can't write rules for every possible scratch, dent, or crack. The variations are infinite.

**Machine Learning flips this:**

```python
# Machine Learning
def classify_damage(image):
    return model.predict(image)  # Model learned the rules from examples
```

Instead of writing rules, you show the model thousands of examples:
- "This is a dent" (1000 images)
- "This is a scratch" (1000 images)
- "This is a crack" (1000 images)

The model **learns** the patterns that distinguish them.

## 1.2 The Core ML Equation

```
ŷ = f(x; θ)

Where:
- x = input (image pixels)
- θ = parameters (weights the model learns)
- f = the model architecture (neural network)
- ŷ = prediction (damage type)
```

**Training** = Finding the best θ that minimizes prediction errors.

## 1.3 Supervised Learning (What We're Doing)

```
┌─────────────────────────────────────────────────────────┐
│                  SUPERVISED LEARNING                     │
├─────────────────────────────────────────────────────────┤
│                                                          │
│   Training Data:                                         │
│   ┌─────────┐      ┌─────────┐      ┌─────────┐         │
│   │ Image 1 │      │ Image 2 │      │ Image 3 │         │
│   │  [dent] │      │[scratch]│      │ [crack] │         │
│   └─────────┘      └─────────┘      └─────────┘         │
│        │                │                │               │
│        └────────────────┼────────────────┘               │
│                         ▼                                │
│                   ┌──────────┐                           │
│                   │  MODEL   │                           │
│                   │ (learns) │                           │
│                   └──────────┘                           │
│                         │                                │
│                         ▼                                │
│                  New Image → "dent" (prediction)         │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

**Key Insight:** The model only learns what you show it. If you never show it a "shattered windshield", it can't classify that.

## 1.4 The Learning Process (Training)

```
┌────────────────────────────────────────────────────────────────────┐
│                         TRAINING LOOP                               │
├────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  For each batch of images:                                          │
│                                                                     │
│  1. FORWARD PASS                                                    │
│     ┌─────────┐     ┌─────────┐     ┌─────────────┐                │
│     │  Image  │ ──▶ │  Model  │ ──▶ │ Prediction  │                │
│     │ (input) │     │  f(x;θ) │     │ "scratch"   │                │
│     └─────────┘     └─────────┘     └─────────────┘                │
│                                            │                        │
│  2. CALCULATE LOSS                         ▼                        │
│     ┌─────────────┐     ┌─────────────┐   ┌─────────┐              │
│     │ Prediction  │     │ True Label  │   │  Loss   │              │
│     │ "scratch"   │ vs  │   "dent"    │ = │  2.3    │              │
│     └─────────────┘     └─────────────┘   └─────────┘              │
│                                                  │                  │
│  3. BACKWARD PASS (Backpropagation)              │                  │
│     Calculate gradients: ∂Loss/∂θ                │                  │
│     "How much did each weight contribute         │                  │
│      to this error?"                             │                  │
│                                                  ▼                  │
│  4. UPDATE WEIGHTS                                                  │
│     θ_new = θ_old - learning_rate × gradient                       │
│     "Adjust weights to reduce error"                                │
│                                                                     │
│  Repeat 1000s of times until loss is small                         │
│                                                                     │
└────────────────────────────────────────────────────────────────────┘
```

---

# 2. Neural Networks Deep Dive

## 2.1 What is a Neuron?

A neuron is just a mathematical function:

```
output = activation(Σ(weight_i × input_i) + bias)

In code:
def neuron(inputs, weights, bias):
    z = sum(w * x for w, x in zip(weights, inputs)) + bias
    return activation(z)
```

**Visual:**

```
        inputs      weights
           │           │
     x1 ───┼─── w1 ───┐
           │          │
     x2 ───┼─── w2 ───┼──▶ Σ + b ──▶ activation ──▶ output
           │          │
     x3 ───┼─── w3 ───┘
```

**Example with numbers:**

```python
inputs = [0.5, 0.3, 0.2]   # Pixel values (simplified)
weights = [0.4, -0.2, 0.8]  # Learned during training
bias = 0.1

# Weighted sum
z = (0.5 × 0.4) + (0.3 × -0.2) + (0.2 × 0.8) + 0.1
z = 0.2 + (-0.06) + 0.16 + 0.1
z = 0.4

# Activation (ReLU)
output = max(0, z) = 0.4
```

## 2.2 Why Activation Functions?

Without activation functions, a neural network is just linear algebra:

```
y = W3 × (W2 × (W1 × x))
  = (W3 × W2 × W1) × x
  = W_combined × x  # Still just a linear transformation!
```

**Activation functions add non-linearity**, allowing the network to learn complex patterns.

### Common Activation Functions:

```
┌─────────────────────────────────────────────────────────────────────┐
│                      ACTIVATION FUNCTIONS                            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  1. ReLU (Rectified Linear Unit) - Most common                       │
│     f(x) = max(0, x)                                                 │
│                                                                      │
│         │    ╱                                                       │
│         │   ╱                                                        │
│         │  ╱                                                         │
│     ────┼──────────                                                  │
│         │                                                            │
│     Pros: Fast, prevents vanishing gradient                          │
│     Cons: "Dead neurons" if always negative                          │
│                                                                      │
│  2. Sigmoid - Used for binary classification output                  │
│     f(x) = 1 / (1 + e^(-x))                                         │
│                                                                      │
│         │    ────────                                                │
│         │   ╱                                                        │
│         │  ╱                                                         │
│     ────┼──                                                          │
│         │                                                            │
│     Output: 0 to 1 (probability)                                     │
│                                                                      │
│  3. Softmax - Used for multi-class classification output             │
│     f(x_i) = e^(x_i) / Σ(e^(x_j))                                   │
│                                                                      │
│     Converts raw scores to probabilities that sum to 1               │
│     Example: [2.0, 1.0, 0.1] → [0.7, 0.2, 0.1]                       │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

## 2.3 Layers - Stacking Neurons

```
┌─────────────────────────────────────────────────────────────────────┐
│                    NEURAL NETWORK ARCHITECTURE                       │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│    Input          Hidden Layer 1      Hidden Layer 2      Output     │
│    Layer                                                             │
│                                                                      │
│     (x1) ─────────── (●) ─────────────── (●) ──────────── [dent]    │
│           ╲        ╱     ╲             ╱     ╲                       │
│     (x2) ───╲────╱─────────╲─────────╱─────────╲───────── [scratch] │
│             ╲  ╱             ╲     ╱             ╲                   │
│     (x3) ────╲╱───── (●) ─────╲───╱───── (●) ─────╲────── [crack]   │
│              ╱╲             ╱     ╲             ╱                    │
│     (x4) ──╱────╲─────────╱─────────╲─────────╱───────── [shatter]  │
│           ╱        ╲     ╱             ╲     ╱                       │
│     (x5) ─────────── (●) ─────────────── (●)                         │
│                                                                      │
│    224×224×3       128 neurons          64 neurons        4 classes  │
│    = 150,528                                                         │
│    inputs                                                            │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

## 2.4 How Images Become Numbers

An image is a 3D array of numbers:

```python
image.shape = (224, 224, 3)
#             height, width, channels (RGB)

# Each pixel has 3 values (0-255):
pixel = [142, 87, 203]  # R, G, B

# Normalized to 0-1:
pixel_normalized = [0.557, 0.341, 0.796]
```

**Total inputs for a 224×224 RGB image:**
```
224 × 224 × 3 = 150,528 numbers
```

This is why we need special architectures for images...

## 2.5 Convolutional Neural Networks (CNNs)

Regular neural networks don't work well for images because:
1. Too many parameters (150K inputs × 1000 neurons = 150M weights!)
2. They don't understand spatial relationships
3. They're not translation invariant (a scratch in top-left ≠ scratch in bottom-right)

**CNNs solve this with convolutions:**

```
┌─────────────────────────────────────────────────────────────────────┐
│                         CONVOLUTION OPERATION                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│   Input Image (5×5)              Filter/Kernel (3×3)                 │
│   ┌───┬───┬───┬───┬───┐         ┌───┬───┬───┐                       │
│   │ 1 │ 2 │ 3 │ 0 │ 1 │         │ 1 │ 0 │-1 │                       │
│   ├───┼───┼───┼───┼───┤         ├───┼───┼───┤                       │
│   │ 4 │ 5 │ 6 │ 1 │ 2 │         │ 1 │ 0 │-1 │   ← Edge detector     │
│   ├───┼───┼───┼───┼───┤         ├───┼───┼───┤                       │
│   │ 7 │ 8 │ 9 │ 2 │ 3 │         │ 1 │ 0 │-1 │                       │
│   ├───┼───┼───┼───┼───┤         └───┴───┴───┘                       │
│   │ 2 │ 3 │ 4 │ 5 │ 6 │                                              │
│   ├───┼───┼───┼───┼───┤         Output (3×3)                         │
│   │ 1 │ 0 │ 1 │ 2 │ 3 │         ┌───┬───┬───┐                       │
│   └───┴───┴───┴───┴───┘         │-6 │-8 │...│                       │
│                                  ├───┼───┼───┤                       │
│   Slide filter across image,    │...│...│...│                       │
│   multiply & sum at each        ├───┼───┼───┤                       │
│   position                      │...│...│...│                       │
│                                  └───┴───┴───┘                       │
│                                                                      │
│   Calculation at position (0,0):                                     │
│   (1×1)+(2×0)+(3×-1)+(4×1)+(5×0)+(6×-1)+(7×1)+(8×0)+(9×-1)         │
│   = 1 + 0 - 3 + 4 + 0 - 6 + 7 + 0 - 9 = -6                          │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

**Key Insight:** The filter **learns** what patterns to detect. Early layers detect edges, later layers detect complex patterns like "dent shape" or "crack texture".

## 2.6 CNN Architecture Breakdown

```
┌─────────────────────────────────────────────────────────────────────┐
│                    CNN FOR IMAGE CLASSIFICATION                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  INPUT        CONV LAYERS              CLASSIFICATION HEAD          │
│  (Image)      (Feature Extraction)     (Decision Making)            │
│                                                                      │
│  ┌──────┐    ┌──────┐  ┌──────┐  ┌──────┐    ┌──────┐    ┌──────┐  │
│  │      │    │      │  │      │  │      │    │      │    │ dent │  │
│  │ 224  │ ─▶ │ 112  │─▶│  56  │─▶│  7   │ ─▶ │ 1280 │ ─▶ │scratch│  │
│  │ ×224 │    │ ×112 │  │ ×56  │  │ ×7   │    │vector│    │crack │  │
│  │ ×3   │    │ ×64  │  │ ×128 │  │ ×256 │    │      │    │shatter│  │
│  └──────┘    └──────┘  └──────┘  └──────┘    └──────┘    └──────┘  │
│                                                                      │
│   Raw         Edges     Textures   Parts    Features    Prediction  │
│   Pixels      Lines     Patterns   Shapes   Combined    Probabilities│
│                                                                      │
│  Each CONV block typically contains:                                 │
│  - Convolution layer (pattern detection)                             │
│  - Batch Normalization (training stability)                          │
│  - Activation (ReLU)                                                 │
│  - Pooling (dimension reduction)                                     │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

## 2.7 Loss Function - Measuring Errors

For multi-class classification, we use **Cross-Entropy Loss**:

```python
# Model prediction (after softmax)
prediction = [0.7, 0.1, 0.15, 0.05]  # [dent, scratch, crack, shatter]

# True label (one-hot encoded)
true_label = [1, 0, 0, 0]  # It's a dent

# Cross-Entropy Loss
loss = -Σ(true_label_i × log(prediction_i))
     = -(1 × log(0.7) + 0 × log(0.1) + 0 × log(0.15) + 0 × log(0.05))
     = -log(0.7)
     = 0.357
```

**Intuition:**
- If prediction is correct (high probability for true class): loss is LOW
- If prediction is wrong (low probability for true class): loss is HIGH

```
Prediction for true class    Loss
       0.99                   0.01  (very confident & correct)
       0.7                    0.36  (correct but not confident)
       0.1                    2.30  (wrong!)
       0.01                   4.60  (very wrong!)
```

## 2.8 Backpropagation - How Learning Happens

This is where the magic happens. After calculating loss, we need to figure out how to adjust each weight.

**The Chain Rule:**

```
┌─────────────────────────────────────────────────────────────────────┐
│                        BACKPROPAGATION                               │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Forward Pass:                                                       │
│  x ──▶ Layer1 ──▶ Layer2 ──▶ Layer3 ──▶ ŷ ──▶ Loss                  │
│        (w1)       (w2)       (w3)                                    │
│                                                                      │
│  Backward Pass (Chain Rule):                                         │
│                                                                      │
│  ∂Loss   ∂Loss   ∂ŷ      ∂Layer3   ∂Layer2                          │
│  ───── = ───── × ──── × ──────── × ────────                         │
│  ∂w1      ∂ŷ    ∂Layer3  ∂Layer2   ∂w1                              │
│                                                                      │
│  "How much does w1 affect the loss?"                                 │
│                                                                      │
│  Example:                                                            │
│  If ∂Loss/∂w1 = 0.5, it means:                                       │
│  - Increasing w1 by 0.01 would increase loss by 0.005               │
│  - So we should DECREASE w1 to reduce loss                           │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

**Gradient Descent:**

```python
# Update rule
learning_rate = 0.001

for each weight w:
    gradient = compute_gradient(loss, w)  # ∂Loss/∂w
    w = w - learning_rate * gradient

# Intuition:
# - If gradient is positive: increasing w increases loss → decrease w
# - If gradient is negative: increasing w decreases loss → increase w
# - Learning rate controls step size (too big = overshoot, too small = slow)
```

**Visualizing Gradient Descent:**

```
     Loss
       │
       │    ╲
       │     ╲
       │      ╲    ←── Start here (random weights)
       │       ╲
       │        ╲
       │         ╲
       │          ╲  ←── After some training
       │           ╲
       │            ╲_____  ←── Minimum (optimal weights)
       │
       └────────────────────── Weight value
```

## 2.9 Overfitting vs Underfitting

```
┌─────────────────────────────────────────────────────────────────────┐
│               UNDERFITTING vs GOOD FIT vs OVERFITTING                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│   Underfitting              Good Fit              Overfitting        │
│   (Too simple)              (Just right)          (Too complex)      │
│                                                                      │
│      │                        │                       │              │
│    ──┼──────                  │    ╱╲                 │ ╱╲ ╱╲        │
│      │                        │   ╱  ╲                │╱  ╱  ╲       │
│   ●  │  ●                     │● ╱    ╲ ●            │● ╱    ╲●      │
│      │                        │ ╱      ╲             │ ╱      ╲      │
│    ● │    ●                   │╱   ●    ╲            │╱   ●    ╲     │
│      │                        │                      │                │
│                                                                      │
│   Training: 60%              Training: 95%          Training: 99%    │
│   Validation: 58%            Validation: 93%        Validation: 70%  │
│                                                                      │
│   Problem: Model too         Good: Generalizes      Problem: Memorized│
│   simple to learn            to new data            training data     │
│   patterns                                                            │
│                                                                      │
│   Fix: More complex          Target this!           Fix: Regularization│
│   model, more training                              dropout, more data │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

# 3. Image Classification Architectures

Now that you understand the fundamentals, let's look at the architectures you can use.

## 3.1 Architecture Evolution Timeline

```
2012        2014        2015        2016        2019        2020+
 │           │           │           │           │           │
AlexNet → VGGNet → ResNet → MobileNet → EfficientNet → ConvNeXt
 │           │           │           │           │         ViT
 │           │           │           │           │           │
 8 layers   19 layers  152 layers  Lightweight  Optimized  Transformers
 60M params 144M params 60M params  3M params   5M params   for images
```

## 3.2 Architecture Comparison

| Architecture | Params | Accuracy (ImageNet) | Speed | Best For |
|--------------|--------|---------------------|-------|----------|
| **YOLOv8-cls** | 3-25M | 75-84% | Very Fast | Production, your team knows it |
| **EfficientNet-B0** | 5M | 77% | Fast | Mobile, good accuracy/size ratio |
| **ResNet-50** | 25M | 76% | Medium | Learning, well documented |
| **MobileNetV3** | 5M | 75% | Very Fast | Mobile-first |
| **ConvNeXt-Tiny** | 28M | 82% | Medium | State-of-the-art CNN |
| **ViT-Base** | 86M | 85% | Slow | Best accuracy, needs lots of data |

## 3.3 Detailed Architecture Breakdown

### Option 1: YOLOv8-cls (Recommended for You)

```
┌─────────────────────────────────────────────────────────────────────┐
│                         YOLOv8-CLS ARCHITECTURE                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐         │
│  │   Stem   │ → │ C2f Block│ → │ C2f Block│ → │ C2f Block│         │
│  │  Conv    │   │   ×3     │   │   ×6     │   │   ×6     │         │
│  └──────────┘   └──────────┘   └──────────┘   └──────────┘         │
│       │                                              │               │
│       ▼                                              ▼               │
│  224×224×3                                       7×7×512            │
│                                                      │               │
│                                          ┌───────────┘               │
│                                          ▼                           │
│                                    ┌──────────┐                      │
│                                    │ Global   │                      │
│                                    │ AvgPool  │                      │
│                                    └──────────┘                      │
│                                          │                           │
│                                          ▼                           │
│                                    ┌──────────┐                      │
│                                    │   FC     │                      │
│                                    │ Softmax  │                      │
│                                    └──────────┘                      │
│                                          │                           │
│                                          ▼                           │
│                               [dent, scratch, crack, shatter]        │
│                                                                      │
│  VARIANTS:                                                           │
│  - YOLOv8n-cls: 1.5M params, fast, good for edge                     │
│  - YOLOv8s-cls: 6M params, balanced                                  │
│  - YOLOv8m-cls: 17M params, high accuracy                            │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

**Pros:**
- Your team already knows YOLO
- Single codebase for detection + classification
- Easy to train and deploy
- Good accuracy for your use case

**Cons:**
- Not the absolute best accuracy (but good enough for 95%+ on your data)
- Less documentation for classification vs detection

### Option 2: EfficientNet-B0 (Best Accuracy/Size Ratio)

```
┌─────────────────────────────────────────────────────────────────────┐
│                    EFFICIENTNET ARCHITECTURE                         │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Key Innovation: Compound Scaling                                    │
│                                                                      │
│  Instead of just making network deeper or wider:                     │
│  - Scale depth (more layers): d = α^φ                               │
│  - Scale width (more channels): w = β^φ                             │
│  - Scale resolution (larger images): r = γ^φ                        │
│                                                                      │
│  Where φ is a user-defined coefficient (B0=1, B7=7)                  │
│                                                                      │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │                    MBConv Blocks (×16)                        │  │
│  │  ┌─────────────────────────────────────────────────────────┐  │  │
│  │  │  Input                                                   │  │  │
│  │  │    ↓                                                     │  │  │
│  │  │  1×1 Conv (Expand)                                       │  │  │
│  │  │    ↓                                                     │  │  │
│  │  │  3×3 DepthwiseConv                                       │  │  │
│  │  │    ↓                                                     │  │  │
│  │  │  Squeeze-and-Excitation                                  │  │  │
│  │  │    ↓                                                     │  │  │
│  │  │  1×1 Conv (Project)                                      │  │  │
│  │  │    ↓                                                     │  │  │
│  │  │  + Skip Connection                                       │  │  │
│  │  └─────────────────────────────────────────────────────────┘  │  │
│  └───────────────────────────────────────────────────────────────┘  │
│                                                                      │
│  B0: 5.3M params, 224×224 input, 77% ImageNet                        │
│  B3: 12M params, 300×300 input, 82% ImageNet                         │
│  B7: 66M params, 600×600 input, 84% ImageNet                         │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

**Pros:**
- Best accuracy for its size
- Well-optimized for mobile
- Great transfer learning performance
- Lots of pretrained weights available

**Cons:**
- More complex to understand
- Slightly harder to train

### Option 3: ResNet-50 (Best for Learning)

```
┌─────────────────────────────────────────────────────────────────────┐
│                       RESNET ARCHITECTURE                            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Key Innovation: Skip Connections (Residual Learning)                │
│                                                                      │
│  Problem: Deep networks are hard to train (vanishing gradients)      │
│  Solution: Let gradients flow through shortcut connections           │
│                                                                      │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │               RESIDUAL BLOCK                                 │    │
│  │                                                              │    │
│  │    Input ──────────────────────────────────┐                 │    │
│  │      │                                     │                 │    │
│  │      ▼                                     │                 │    │
│  │  ┌───────┐                                 │                 │    │
│  │  │ Conv  │                                 │                 │    │
│  │  │ BN    │                                 │                 │    │
│  │  │ ReLU  │                                 │ (Skip/Shortcut) │    │
│  │  └───────┘                                 │                 │    │
│  │      │                                     │                 │    │
│  │      ▼                                     │                 │    │
│  │  ┌───────┐                                 │                 │    │
│  │  │ Conv  │                                 │                 │    │
│  │  │ BN    │                                 │                 │    │
│  │  └───────┘                                 │                 │    │
│  │      │                                     │                 │    │
│  │      └──────────────── + ◄─────────────────┘                 │    │
│  │                        │                                     │    │
│  │                        ▼                                     │    │
│  │                      ReLU                                    │    │
│  │                        │                                     │    │
│  │                      Output                                  │    │
│  │                                                              │    │
│  │  F(x) + x  instead of just F(x)                              │    │
│  │  "Learn the residual, not the full mapping"                  │    │
│  │                                                              │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                                                      │
│  ResNet-18:  11M params, 69% ImageNet                                │
│  ResNet-50:  25M params, 76% ImageNet                                │
│  ResNet-152: 60M params, 78% ImageNet                                │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

**Pros:**
- Most well-documented architecture
- Great for learning fundamentals
- Easy to understand and modify
- Excellent transfer learning

**Cons:**
- Larger than necessary for your use case
- Older architecture (2015)

---

# 4. Model Comparison & Selection

## 4.1 For Your Use Case (Vehicle Damage Classification)

| Criterion | YOLOv8-cls | EfficientNet-B0 | ResNet-50 |
|-----------|------------|-----------------|-----------|
| **Team Familiarity** | ★★★★★ | ★★☆☆☆ | ★★★☆☆ |
| **Training Speed** | ★★★★★ | ★★★★☆ | ★★★☆☆ |
| **Inference Speed** | ★★★★★ | ★★★★☆ | ★★★☆☆ |
| **Accuracy (your data)** | ★★★★☆ | ★★★★★ | ★★★★☆ |
| **Browser Export** | ★★★★☆ | ★★★★★ | ★★★★☆ |
| **Mobile Export** | ★★★★☆ | ★★★★★ | ★★★☆☆ |
| **Documentation** | ★★★★☆ | ★★★★★ | ★★★★★ |
| **Model Size** | 6MB (small) | 20MB | 100MB |

## 4.2 My Recommendation

```
┌─────────────────────────────────────────────────────────────────────┐
│                        RECOMMENDATION                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  PRIMARY: YOLOv8s-cls                                                │
│  ─────────────────────                                               │
│  - Your team knows YOLO                                              │
│  - 6M params, fast inference                                         │
│  - Easy ONNX export                                                  │
│  - Good accuracy for 4-6 classes                                     │
│                                                                      │
│  ALTERNATIVE: EfficientNet-B0                                        │
│  ─────────────────────────────                                       │
│  - If you want the absolute best accuracy/size ratio                 │
│  - Better for browser deployment (TensorFlow.js friendly)            │
│  - More community resources                                          │
│                                                                      │
│  FOR LEARNING: ResNet-50                                             │
│  ───────────────────────                                             │
│  - Best documentation                                                │
│  - Easiest to understand internals                                   │
│  - Great for your first model                                        │
│                                                                      │
│  ═══════════════════════════════════════════════════════════════    │
│                                                                      │
│  SUGGESTION: Build with ResNet-50 first (learning), then             │
│              switch to YOLOv8-cls for production.                    │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

# 5. Building the Model

## 5.1 Project Setup

```bash
# Create project structure
mkdir -p vehicle-damage-classifier/{data,models,exports,notebooks}
cd vehicle-damage-classifier

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install torch torchvision
pip install ultralytics  # For YOLOv8
pip install timm  # For EfficientNet, ResNet
pip install onnx onnxruntime
pip install albumentations  # Data augmentation
pip install tensorboard  # Training visualization
pip install matplotlib seaborn  # Plotting
```

## 5.2 Data Organization

```
data/
├── train/
│   ├── dent/
│   │   ├── img001.jpg
│   │   ├── img002.jpg
│   │   └── ... (800+ images)
│   ├── scratch/
│   │   └── ... (800+ images)
│   ├── crack/
│   │   └── ... (800+ images)
│   └── shatter/
│       └── ... (800+ images)
├── val/
│   ├── dent/
│   │   └── ... (100+ images)
│   ├── scratch/
│   ├── crack/
│   └── shatter/
└── test/
    ├── dent/
    │   └── ... (100+ images)
    ├── scratch/
    ├── crack/
    └── shatter/

Split ratio: 80% train, 10% val, 10% test
Minimum: 500 images per class for good results
```

## 5.3 Implementation: ResNet-50 (For Learning)

```python
# train_resnet.py
"""
Vehicle Damage Classifier using ResNet-50
For learning purposes - well documented
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from pathlib import Path
import matplotlib.pyplot as plt

# ============================================================
# STEP 1: CONFIGURATION
# ============================================================

class Config:
    # Data
    data_dir = Path("data")
    num_classes = 4  # dent, scratch, crack, shatter
    class_names = ["dent", "scratch", "crack", "shatter"]

    # Model
    model_name = "resnet50"
    pretrained = True  # Use ImageNet weights

    # Training
    batch_size = 32
    num_epochs = 20
    learning_rate = 0.001
    weight_decay = 1e-4

    # Hardware
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Output
    save_dir = Path("models")

config = Config()

# ============================================================
# STEP 2: DATA LOADING & AUGMENTATION
# ============================================================

# Training transforms (with augmentation)
train_transform = transforms.Compose([
    # Resize to slightly larger, then crop (data augmentation)
    transforms.Resize(256),
    transforms.RandomCrop(224),

    # Random horizontal flip (scratch on left = scratch on right)
    transforms.RandomHorizontalFlip(p=0.5),

    # Color augmentation (different lighting conditions)
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.1
    ),

    # Random rotation (damage can be at any angle)
    transforms.RandomRotation(15),

    # Convert to tensor (H,W,C) → (C,H,W), values 0-255 → 0-1
    transforms.ToTensor(),

    # Normalize with ImageNet stats (because we use pretrained weights)
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Validation/Test transforms (no augmentation)
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Create datasets
train_dataset = datasets.ImageFolder(
    config.data_dir / "train",
    transform=train_transform
)
val_dataset = datasets.ImageFolder(
    config.data_dir / "val",
    transform=val_transform
)

# Create data loaders
train_loader = DataLoader(
    train_dataset,
    batch_size=config.batch_size,
    shuffle=True,  # Shuffle for training
    num_workers=4,  # Parallel data loading
    pin_memory=True  # Faster GPU transfer
)
val_loader = DataLoader(
    val_dataset,
    batch_size=config.batch_size,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")
print(f"Classes: {train_dataset.classes}")

# ============================================================
# STEP 3: MODEL ARCHITECTURE
# ============================================================

def create_model(num_classes, pretrained=True):
    """
    Create ResNet-50 model with custom classification head.

    Transfer Learning Strategy:
    1. Load pretrained weights (learned on 1.2M ImageNet images)
    2. Replace final layer for our classes
    3. Fine-tune the entire network
    """

    # Load pretrained ResNet-50
    model = models.resnet50(pretrained=pretrained)

    # Original final layer: nn.Linear(2048, 1000)  # 1000 ImageNet classes
    # We need: nn.Linear(2048, 4)  # 4 damage classes

    # Get the number of input features to the final layer
    num_features = model.fc.in_features  # 2048

    # Replace the final layer
    model.fc = nn.Sequential(
        nn.Dropout(0.5),  # Regularization to prevent overfitting
        nn.Linear(num_features, num_classes)
    )

    return model

model = create_model(config.num_classes, config.pretrained)
model = model.to(config.device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# ============================================================
# STEP 4: LOSS FUNCTION & OPTIMIZER
# ============================================================

# Cross-Entropy Loss for multi-class classification
criterion = nn.CrossEntropyLoss()

# Adam optimizer with weight decay (L2 regularization)
optimizer = optim.AdamW(
    model.parameters(),
    lr=config.learning_rate,
    weight_decay=config.weight_decay
)

# Learning rate scheduler: reduce LR when validation loss plateaus
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.1,  # Reduce LR by 10x
    patience=3,  # Wait 3 epochs before reducing
    verbose=True
)

# ============================================================
# STEP 5: TRAINING LOOP
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()  # Set to training mode (enables dropout, batch norm updates)

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        # Move to GPU
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(images)  # Shape: (batch_size, num_classes)
        loss = criterion(outputs, labels)

        # Backward pass
        optimizer.zero_grad()  # Clear previous gradients
        loss.backward()  # Compute gradients
        optimizer.step()  # Update weights

        # Statistics
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)  # Get class with highest probability
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # Print progress every 10 batches
        if (batch_idx + 1) % 10 == 0:
            print(f"  Batch {batch_idx + 1}/{len(loader)}, "
                  f"Loss: {loss.item():.4f}, "
                  f"Acc: {100. * correct / total:.2f}%")

    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc

def validate(model, loader, criterion, device):
    """Validate the model."""
    model.eval()  # Set to evaluation mode (disables dropout)

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():  # No gradients needed for validation
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc

# Training loop
history = {
    'train_loss': [], 'train_acc': [],
    'val_loss': [], 'val_acc': []
}

best_val_acc = 0.0

print(f"\nTraining on {config.device}")
print("=" * 50)

for epoch in range(config.num_epochs):
    print(f"\nEpoch {epoch + 1}/{config.num_epochs}")
    print("-" * 30)

    # Train
    train_loss, train_acc = train_one_epoch(
        model, train_loader, criterion, optimizer, config.device
    )

    # Validate
    val_loss, val_acc = validate(
        model, val_loader, criterion, config.device
    )

    # Update learning rate
    scheduler.step(val_loss)

    # Save history
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)

    print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
    print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        config.save_dir.mkdir(exist_ok=True)
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
            'class_names': config.class_names
        }, config.save_dir / 'best_model.pth')
        print(f"Saved best model with accuracy: {val_acc:.2f}%")

print("\n" + "=" * 50)
print(f"Training complete! Best validation accuracy: {best_val_acc:.2f}%")

# ============================================================
# STEP 6: VISUALIZATION
# ============================================================

def plot_training_history(history):
    """Plot training curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    ax1.plot(history['train_loss'], label='Train')
    ax1.plot(history['val_loss'], label='Validation')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss over epochs')
    ax1.legend()

    # Accuracy
    ax2.plot(history['train_acc'], label='Train')
    ax2.plot(history['val_acc'], label='Validation')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy over epochs')
    ax2.legend()

    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

plot_training_history(history)
```

## 5.4 Implementation: YOLOv8-cls (For Production)

```python
# train_yolo.py
"""
Vehicle Damage Classifier using YOLOv8
For production - simpler API, faster training
"""

from ultralytics import YOLO
from pathlib import Path

# ============================================================
# TRAINING (Much simpler with YOLO!)
# ============================================================

# Data directory structure same as before
data_dir = "data"

# Create/load model
model = YOLO('yolov8s-cls.pt')  # Start with pretrained weights

# Train
results = model.train(
    data=data_dir,
    epochs=50,
    imgsz=224,
    batch=32,
    device=0,  # GPU 0, or 'cpu'
    workers=4,
    project='runs/classify',
    name='damage_detector',

    # Augmentation (built-in)
    hsv_h=0.015,  # Hue augmentation
    hsv_s=0.7,    # Saturation augmentation
    hsv_v=0.4,    # Value augmentation
    degrees=15,   # Rotation
    translate=0.1,
    scale=0.5,
    fliplr=0.5,   # Horizontal flip

    # Optimization
    lr0=0.01,     # Initial learning rate
    lrf=0.01,     # Final learning rate (fraction of lr0)
    momentum=0.937,
    weight_decay=0.0005,

    # Early stopping
    patience=10,
)

# ============================================================
# INFERENCE
# ============================================================

# Load trained model
model = YOLO('runs/classify/damage_detector/weights/best.pt')

# Predict on single image
results = model('test_image.jpg')

# Get results
for result in results:
    probs = result.probs  # Classification probabilities
    print(f"Top 1 class: {result.names[probs.top1]} ({probs.top1conf:.2f})")
    print(f"Top 5: {probs.top5}")

# ============================================================
# VALIDATION
# ============================================================

metrics = model.val()
print(f"Top-1 Accuracy: {metrics.top1:.2f}%")
print(f"Top-5 Accuracy: {metrics.top5:.2f}%")
```

---

# 6. Training Deep Dive

## 6.1 Understanding What the Model Learns

```
┌─────────────────────────────────────────────────────────────────────┐
│           WHAT EACH LAYER LEARNS (Visualization)                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│   Layer 1-2 (Early):     Edges, colors, basic textures              │
│   ┌───────────────────────────────────────────────────────────┐     │
│   │ ╱ │ ─ │ ╲ │ ● │ ▓░▓ │ ═══ │ ║║║ │ ╔══╗ │                 │     │
│   │   edges   dots  textures  lines   patterns                │     │
│   └───────────────────────────────────────────────────────────┘     │
│                                                                      │
│   Layer 3-4 (Middle):    Combinations, simple shapes                 │
│   ┌───────────────────────────────────────────────────────────┐     │
│   │ ◯ │ □ │ ╱╲ │ curved │ parallel │ circular              │     │
│   │      shapes   lines     lines     patterns               │     │
│   └───────────────────────────────────────────────────────────┘     │
│                                                                      │
│   Layer 5+ (Deep):       Complex patterns, object parts              │
│   ┌───────────────────────────────────────────────────────────┐     │
│   │ ⊗ dent   │ ∿ scratch │ ⫽ crack │ ✱ shatter │             │     │
│   │ patterns │ patterns  │ patterns│ patterns  │             │     │
│   └───────────────────────────────────────────────────────────┘     │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

## 6.2 Hyperparameter Tuning Guide

| Parameter | What it does | Too Low | Too High | Good Starting Point |
|-----------|--------------|---------|----------|---------------------|
| **Learning Rate** | Step size for weight updates | Slow learning, stuck | Overshoots, unstable | 0.001 (with pretrain) |
| **Batch Size** | Images per gradient update | Noisy gradients | Memory issues, poor generalization | 32 |
| **Epochs** | Full passes through data | Underfitting | Overfitting, wasted time | 20-50 |
| **Weight Decay** | L2 regularization | Overfitting | Underfitting | 1e-4 |
| **Dropout** | Random neuron deactivation | Overfitting | Underfitting | 0.5 |

## 6.3 Data Augmentation Explained

```python
# Why augmentation matters:

# WITHOUT augmentation:
# Model sees: dent_at_center.jpg 1000 times
# Model learns: "dent is always at center"
# Test image with dent at corner → FAILS

# WITH augmentation:
# Model sees: dent_at_center.jpg with random:
#   - rotation (dent at different angles)
#   - flip (dent on left/right)
#   - crop (dent at different positions)
#   - brightness (different lighting)
# Model learns: "dent is a circular indent regardless of position/lighting"
# Test image with dent at corner → WORKS

# Visual example:
# Original:     Augmented versions:
#   ┌───┐       ┌───┐ ┌───┐ ┌───┐ ┌───┐
#   │ ● │  →    │● │ │  ●│ │ ●̣ │ │ ◐ │
#   └───┘       └───┘ └───┘ └───┘ └───┘
#               flip  move  bright rotate
```

## 6.4 Transfer Learning Explained

```
┌─────────────────────────────────────────────────────────────────────┐
│                     TRANSFER LEARNING                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  SCENARIO 1: Training from Scratch                                   │
│  ──────────────────────────────────                                  │
│  - Random weights                                                    │
│  - Needs 100K+ images                                                │
│  - Weeks of training                                                 │
│  - GPU-intensive                                                     │
│                                                                      │
│  SCENARIO 2: Transfer Learning (What We Do)                          │
│  ───────────────────────────────────────────                         │
│  - Start with ImageNet weights                                       │
│  - Needs 1K-10K images                                               │
│  - Hours of training                                                 │
│  - Can train on modest GPU                                           │
│                                                                      │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │                                                              │    │
│  │  ImageNet Model (1000 classes)                               │    │
│  │  ┌─────────────────────────────────────────────┐  ┌──────┐  │    │
│  │  │ Conv layers (feature extraction)            │→ │ FC   │  │    │
│  │  │ [Pretrained - keep these!]                  │  │1000  │  │    │
│  │  └─────────────────────────────────────────────┘  └──────┘  │    │
│  │                          │                           ↓       │    │
│  │                          │                        REPLACE    │    │
│  │                          ▼                           ↓       │    │
│  │  Our Model (4 classes)                                       │    │
│  │  ┌─────────────────────────────────────────────┐  ┌──────┐  │    │
│  │  │ Conv layers (feature extraction)            │→ │ FC   │  │    │
│  │  │ [Same pretrained weights]                   │  │  4   │  │    │
│  │  └─────────────────────────────────────────────┘  └──────┘  │    │
│  │                                                              │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                                                      │
│  Why it works:                                                       │
│  - Early layers detect edges, textures (universal)                   │
│  - We only need to teach it "what is a dent vs scratch"             │
│  - Not "what is an edge" (already knows)                             │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

# 7. Deployment to All Platforms

## 7.1 Export Formats Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                       EXPORT FORMAT FLOW                             │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│                     ┌──────────────┐                                 │
│                     │   PyTorch    │                                 │
│                     │   .pt/.pth   │                                 │
│                     └──────┬───────┘                                 │
│                            │                                         │
│            ┌───────────────┼───────────────┐                         │
│            │               │               │                         │
│            ▼               ▼               ▼                         │
│     ┌──────────┐    ┌──────────┐    ┌──────────┐                    │
│     │   ONNX   │    │ TorchScript│   │ TFLite   │                    │
│     │  .onnx   │    │   .torchscript│ │ .tflite  │                    │
│     └────┬─────┘    └──────────┘    └────┬─────┘                    │
│          │                                │                          │
│    ┌─────┴──────┐                        │                          │
│    │            │                        │                          │
│    ▼            ▼                        ▼                          │
│ ┌──────┐  ┌──────────┐            ┌──────────┐                      │
│ │ONNX.js│  │ONNX      │            │TFLite    │                      │
│ │Browser│  │Runtime   │            │Mobile    │                      │
│ └──────┘  │Desktop   │            │iOS/Android│                      │
│           └──────────┘            └──────────┘                      │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

## 7.2 Export to ONNX (Universal Format)

```python
# export_onnx.py
"""
Export trained model to ONNX format.
ONNX works on: Browser (ONNX.js), Desktop (ONNX Runtime), Mobile
"""

import torch
from train_resnet import create_model, Config

# Load trained model
config = Config()
model = create_model(config.num_classes, pretrained=False)
checkpoint = torch.load('models/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Create dummy input (same shape as training)
dummy_input = torch.randn(1, 3, 224, 224)

# Export to ONNX
torch.onnx.export(
    model,
    dummy_input,
    'exports/damage_classifier.onnx',

    # Export options
    export_params=True,  # Include weights
    opset_version=12,    # ONNX version (12 is widely supported)
    do_constant_folding=True,  # Optimization

    # Input/output names
    input_names=['image'],
    output_names=['prediction'],

    # Dynamic batch size
    dynamic_axes={
        'image': {0: 'batch_size'},
        'prediction': {0: 'batch_size'}
    }
)

print("Exported to ONNX!")

# Verify the model
import onnx
import onnxruntime as ort
import numpy as np

# Check model is valid
onnx_model = onnx.load('exports/damage_classifier.onnx')
onnx.checker.check_model(onnx_model)
print("ONNX model is valid!")

# Test inference
ort_session = ort.InferenceSession('exports/damage_classifier.onnx')
ort_inputs = {'image': np.random.randn(1, 3, 224, 224).astype(np.float32)}
ort_outputs = ort_session.run(None, ort_inputs)
print(f"Output shape: {ort_outputs[0].shape}")
print(f"Predictions: {ort_outputs[0]}")
```

## 7.3 Browser Deployment (ONNX.js)

```html
<!-- index.html -->
<!DOCTYPE html>
<html>
<head>
    <title>Vehicle Damage Classifier</title>
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort.min.js"></script>
    <style>
        body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
        #preview { max-width: 400px; margin: 20px 0; }
        #result { font-size: 24px; margin: 20px 0; }
        .confidence { font-size: 14px; color: #666; }
    </style>
</head>
<body>
    <h1>Vehicle Damage Classifier</h1>
    <p>Upload an image of vehicle damage to classify it.</p>

    <input type="file" id="imageUpload" accept="image/*">
    <img id="preview" style="display: none;">

    <div id="result"></div>
    <div id="allPredictions"></div>

    <script>
        const CLASS_NAMES = ['dent', 'scratch', 'crack', 'shatter'];
        const IMAGE_SIZE = 224;

        // ImageNet normalization values
        const MEAN = [0.485, 0.456, 0.406];
        const STD = [0.229, 0.224, 0.225];

        let session = null;

        // Load model on page load
        async function loadModel() {
            try {
                session = await ort.InferenceSession.create('./damage_classifier.onnx');
                console.log('Model loaded successfully!');
            } catch (e) {
                console.error('Failed to load model:', e);
            }
        }

        // Preprocess image
        function preprocessImage(imageElement) {
            // Create canvas for resizing
            const canvas = document.createElement('canvas');
            canvas.width = IMAGE_SIZE;
            canvas.height = IMAGE_SIZE;
            const ctx = canvas.getContext('2d');

            // Draw and resize image
            ctx.drawImage(imageElement, 0, 0, IMAGE_SIZE, IMAGE_SIZE);

            // Get pixel data
            const imageData = ctx.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE);
            const pixels = imageData.data;

            // Convert to tensor format [1, 3, 224, 224]
            const float32Data = new Float32Array(1 * 3 * IMAGE_SIZE * IMAGE_SIZE);

            for (let y = 0; y < IMAGE_SIZE; y++) {
                for (let x = 0; x < IMAGE_SIZE; x++) {
                    const pixelIndex = (y * IMAGE_SIZE + x) * 4;

                    // Normalize: (pixel/255 - mean) / std
                    for (let c = 0; c < 3; c++) {
                        const tensorIndex = c * IMAGE_SIZE * IMAGE_SIZE + y * IMAGE_SIZE + x;
                        const pixelValue = pixels[pixelIndex + c] / 255.0;
                        float32Data[tensorIndex] = (pixelValue - MEAN[c]) / STD[c];
                    }
                }
            }

            return new ort.Tensor('float32', float32Data, [1, 3, IMAGE_SIZE, IMAGE_SIZE]);
        }

        // Softmax function
        function softmax(arr) {
            const maxVal = Math.max(...arr);
            const expArr = arr.map(x => Math.exp(x - maxVal));
            const sumExp = expArr.reduce((a, b) => a + b, 0);
            return expArr.map(x => x / sumExp);
        }

        // Classify image
        async function classifyImage(imageElement) {
            if (!session) {
                console.error('Model not loaded yet');
                return;
            }

            const tensor = preprocessImage(imageElement);

            const startTime = performance.now();
            const results = await session.run({ 'image': tensor });
            const inferenceTime = performance.now() - startTime;

            const output = results.prediction.data;
            const probabilities = softmax(Array.from(output));

            // Get top prediction
            const maxIndex = probabilities.indexOf(Math.max(...probabilities));
            const confidence = probabilities[maxIndex];

            // Display result
            document.getElementById('result').innerHTML = `
                <strong>Prediction: ${CLASS_NAMES[maxIndex].toUpperCase()}</strong>
                <div class="confidence">Confidence: ${(confidence * 100).toFixed(1)}%</div>
                <div class="confidence">Inference time: ${inferenceTime.toFixed(1)}ms</div>
            `;

            // Display all predictions
            let allPreds = '<h3>All Predictions:</h3><ul>';
            probabilities.forEach((prob, idx) => {
                allPreds += `<li>${CLASS_NAMES[idx]}: ${(prob * 100).toFixed(1)}%</li>`;
            });
            allPreds += '</ul>';
            document.getElementById('allPredictions').innerHTML = allPreds;
        }

        // Handle file upload
        document.getElementById('imageUpload').addEventListener('change', function(e) {
            const file = e.target.files[0];
            if (!file) return;

            const reader = new FileReader();
            reader.onload = function(e) {
                const img = document.getElementById('preview');
                img.src = e.target.result;
                img.style.display = 'block';

                img.onload = function() {
                    classifyImage(img);
                };
            };
            reader.readAsDataURL(file);
        });

        // Load model on startup
        loadModel();
    </script>
</body>
</html>
```

## 7.4 Desktop Deployment (Python ONNX Runtime)

```python
# inference_desktop.py
"""
Desktop inference using ONNX Runtime.
Works on Windows, Linux, macOS without PyTorch.
"""

import onnxruntime as ort
import numpy as np
from PIL import Image
import time

class DamageClassifier:
    """Offline damage classifier for desktop applications."""

    CLASS_NAMES = ['dent', 'scratch', 'crack', 'shatter']
    IMAGE_SIZE = 224
    MEAN = np.array([0.485, 0.456, 0.406])
    STD = np.array([0.229, 0.224, 0.225])

    def __init__(self, model_path: str):
        """Load the ONNX model."""
        # Use GPU if available, fallback to CPU
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.session = ort.InferenceSession(model_path, providers=providers)

        # Get input/output names
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        print(f"Model loaded. Using: {self.session.get_providers()[0]}")

    def preprocess(self, image_path: str) -> np.ndarray:
        """Load and preprocess an image."""
        # Load image
        img = Image.open(image_path).convert('RGB')

        # Resize
        img = img.resize((self.IMAGE_SIZE, self.IMAGE_SIZE), Image.BILINEAR)

        # Convert to numpy array
        img_array = np.array(img).astype(np.float32) / 255.0

        # Normalize
        img_array = (img_array - self.MEAN) / self.STD

        # Transpose: HWC → CHW
        img_array = img_array.transpose(2, 0, 1)

        # Add batch dimension
        img_array = img_array[np.newaxis, ...]

        return img_array.astype(np.float32)

    def softmax(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax probabilities."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x)

    def predict(self, image_path: str) -> dict:
        """Classify an image and return predictions."""
        # Preprocess
        input_tensor = self.preprocess(image_path)

        # Inference
        start_time = time.time()
        outputs = self.session.run([self.output_name], {self.input_name: input_tensor})
        inference_time = (time.time() - start_time) * 1000  # ms

        # Post-process
        logits = outputs[0][0]
        probabilities = self.softmax(logits)

        # Get results
        top_idx = np.argmax(probabilities)

        return {
            'class': self.CLASS_NAMES[top_idx],
            'confidence': float(probabilities[top_idx]),
            'all_probabilities': {
                name: float(prob)
                for name, prob in zip(self.CLASS_NAMES, probabilities)
            },
            'inference_time_ms': inference_time
        }

# Example usage
if __name__ == '__main__':
    # Initialize classifier
    classifier = DamageClassifier('exports/damage_classifier.onnx')

    # Classify an image
    result = classifier.predict('test_images/dent_sample.jpg')

    print(f"\nPrediction: {result['class']}")
    print(f"Confidence: {result['confidence']*100:.1f}%")
    print(f"Inference time: {result['inference_time_ms']:.1f}ms")
    print("\nAll probabilities:")
    for name, prob in result['all_probabilities'].items():
        print(f"  {name}: {prob*100:.1f}%")
```

## 7.5 Mobile Deployment (TensorFlow Lite)

```python
# export_tflite.py
"""
Export to TensorFlow Lite for mobile deployment.
"""

import torch
import tensorflow as tf
import onnx
from onnx_tf.backend import prepare
import numpy as np

# Step 1: PyTorch → ONNX (already done)
# See export_onnx.py

# Step 2: ONNX → TensorFlow SavedModel
onnx_model = onnx.load('exports/damage_classifier.onnx')
tf_rep = prepare(onnx_model)
tf_rep.export_graph('exports/tf_model')
print("Exported to TensorFlow SavedModel!")

# Step 3: TensorFlow → TFLite
converter = tf.lite.TFLiteConverter.from_saved_model('exports/tf_model')

# Optimizations for mobile
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]  # FP16 quantization

tflite_model = converter.convert()

# Save
with open('exports/damage_classifier.tflite', 'wb') as f:
    f.write(tflite_model)

print(f"TFLite model size: {len(tflite_model) / 1024 / 1024:.2f} MB")

# Step 4: Test TFLite model
interpreter = tf.lite.Interpreter(model_path='exports/damage_classifier.tflite')
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Test inference
test_input = np.random.randn(1, 3, 224, 224).astype(np.float32)
interpreter.set_tensor(input_details[0]['index'], test_input)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])
print(f"TFLite output shape: {output.shape}")
```

### React Native Integration

```javascript
// DamageClassifier.js (React Native with TFLite)
import { TensorFlowLiteModule } from 'react-native-tflite';

class DamageClassifier {
  constructor() {
    this.model = null;
    this.CLASS_NAMES = ['dent', 'scratch', 'crack', 'shatter'];
  }

  async loadModel() {
    this.model = await TensorFlowLiteModule.loadModel({
      model: require('./assets/damage_classifier.tflite'),
    });
    console.log('Model loaded');
  }

  async classify(imagePath) {
    if (!this.model) {
      throw new Error('Model not loaded');
    }

    const result = await this.model.run({
      input: imagePath,
      inputShape: [1, 3, 224, 224],
      outputShape: [1, 4],
    });

    const probabilities = this.softmax(result.output);
    const maxIdx = probabilities.indexOf(Math.max(...probabilities));

    return {
      class: this.CLASS_NAMES[maxIdx],
      confidence: probabilities[maxIdx],
      allProbabilities: Object.fromEntries(
        this.CLASS_NAMES.map((name, i) => [name, probabilities[i]])
      ),
    };
  }

  softmax(arr) {
    const maxVal = Math.max(...arr);
    const expArr = arr.map((x) => Math.exp(x - maxVal));
    const sumExp = expArr.reduce((a, b) => a + b, 0);
    return expArr.map((x) => x / sumExp);
  }
}

export default DamageClassifier;
```

## 7.6 YOLOv8 Export (Simpler Alternative)

```python
# export_yolo.py
"""
YOLOv8 has built-in export to all formats!
"""

from ultralytics import YOLO

# Load trained model
model = YOLO('runs/classify/damage_detector/weights/best.pt')

# Export to ONNX
model.export(format='onnx', imgsz=224, simplify=True)

# Export to TFLite
model.export(format='tflite', imgsz=224)

# Export to CoreML (iOS)
model.export(format='coreml', imgsz=224)

# Export to TensorRT (NVIDIA GPUs)
model.export(format='engine', imgsz=224)

# All exports are saved alongside the .pt file
print("Exports complete!")

# Inference with ONNX
onnx_model = YOLO('runs/classify/damage_detector/weights/best.onnx')
results = onnx_model('test_image.jpg')
```

---

# 8. Hands-On Project

## 8.1 Complete Project Structure

```
vehicle-damage-classifier/
├── data/
│   ├── train/
│   │   ├── dent/
│   │   ├── scratch/
│   │   ├── crack/
│   │   └── shatter/
│   ├── val/
│   └── test/
├── models/
│   └── best_model.pth
├── exports/
│   ├── damage_classifier.onnx
│   ├── damage_classifier.tflite
│   └── web/
│       ├── index.html
│       └── damage_classifier.onnx
├── src/
│   ├── train_resnet.py
│   ├── train_yolo.py
│   ├── export_onnx.py
│   ├── export_tflite.py
│   └── inference_desktop.py
├── notebooks/
│   └── exploration.ipynb
├── requirements.txt
└── README.md
```

## 8.2 Getting Started Steps

```bash
# 1. Clone and setup
git clone <your-repo>
cd vehicle-damage-classifier
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Prepare data
# Place images in data/train/{class_name}/

# 3. Train (choose one)
python src/train_resnet.py  # For learning
# OR
python src/train_yolo.py    # For production

# 4. Export
python src/export_onnx.py
python src/export_tflite.py

# 5. Test
python src/inference_desktop.py

# 6. Deploy to browser
cp exports/damage_classifier.onnx exports/web/
cd exports/web
python -m http.server 8000
# Open http://localhost:8000
```

## 8.3 What You Should Learn From This Project

| Concept | Where You'll Apply It |
|---------|----------------------|
| Data preprocessing | `train_resnet.py` - transforms |
| Neural network architecture | `create_model()` function |
| Training loop | `train_one_epoch()` function |
| Backpropagation | Happens in `loss.backward()` |
| Transfer learning | Loading pretrained weights |
| Regularization | Dropout, weight decay |
| Model evaluation | Validation loop |
| Model export | ONNX export scripts |
| Cross-platform deployment | Browser, desktop, mobile code |

---

# Quick Reference

## Common Issues & Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| Low accuracy | Insufficient data | Add more images, more augmentation |
| Overfitting | Model memorizing training data | Add dropout, reduce model size, more augmentation |
| Slow training | Large model, no GPU | Use smaller model (YOLOv8n), get GPU |
| Export fails | Unsupported operations | Use opset_version=12, simplify model |
| Browser slow | Large model | Quantize to int8, use smaller model |

## Recommended Learning Path

1. **Week 1**: Run the ResNet training code, understand each component
2. **Week 2**: Experiment with hyperparameters, observe effects
3. **Week 3**: Try YOLOv8, compare results
4. **Week 4**: Export and deploy to browser
5. **Week 5**: Deploy to mobile, optimize for speed

---

*Document generated for hands-on ML learning. Focus on building, experimenting, and iterating.*
