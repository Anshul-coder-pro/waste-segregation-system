# 🤖 EcoSort AI Model Training Guide

## Quick Start (5 Minutes)

The fastest way to get a working AI model is using Google's Teachable Machine:

### Step 1: Access Teachable Machine
Visit: https://teachablemachine.withgoogle.com/

### Step 2: Create Image Project
1. Click **"Get Started"**
2. Select **"Image Project"**
3. Choose **"Standard Image Model"**

### Step 3: Set Up Classes
Create these 3 classes with suggested items:

#### 🌿 Biodegradable
- Fruit peels (banana, apple, orange)
- Vegetable scraps (potato, carrot, lettuce)
- Leaves and flowers
- Paper and cardboard
- Food waste
- Wood pieces

#### ♻️ Recyclable  
- Plastic bottles (PET, HDPE)
- Aluminum cans
- Glass bottles
- Metal containers
- Tin cans
- Paper cups

#### 🚫 Non-Biodegradable
- Batteries
- Electronic waste
- Styrofoam
- Plastic bags
- Mixed waste
- Diapers

### Step 4: Add Training Images

**For EACH class, you need 100-300 images minimum**

**Where to get images:**
1. **Take your own photos** (recommended)
   - Use your phone camera
   - Different angles: front, side, top, 45°
   - Different lighting: bright, dim, outdoor, indoor
   - Different backgrounds: plain, cluttered, natural

2. **Use public datasets**
   - Download from links in `/public/models/README.md`
   - Upload to Teachable Machine

3. **Web scraping** (use responsibly)
   - Google Images search
   - Pexels, Unsplash (free stock photos)

**Upload tips:**
- Drag and drop multiple images at once
- Use "Webcam" button to capture live images
- Enable "Data Augmentation" in settings (flips, rotates images automatically)

### Step 5: Configure Training Settings

Click **"Advanced"** under the Train button:

```
Epochs: 50-100 (recommended: 75)
Batch Size: 16 (or 32 if you have 200+ images per class)
Learning Rate: 0.001 (default is fine)
```

### Step 6: Train Your Model

1. Click **"Train Model"** button
2. Wait 2-5 minutes (depends on image count)
3. Test it with the preview panel on the right
4. Upload test images or use your webcam

### Step 7: Export for TensorFlow.js

1. Click **"Export Model"**
2. Select **"TensorFlow.js"** tab
3. Choose **"Download"** (recommended for this project)
4. A ZIP file will download

### Step 8: Add Model to EcoSort

1. Extract the downloaded ZIP file
2. You'll find 3 files:
   - `model.json`
   - `weights.bin` (or `group1-shard1of1.bin`)
   - `metadata.json`

3. Copy these files to: `/public/models/` folder in this project

4. **That's it!** The app will automatically detect and use your model 🎉

---

## Advanced: Custom Training with Python

For maximum accuracy and control, train a custom model:

### Requirements
```bash
pip install tensorflow numpy pillow scikit-learn tensorflowjs
```

### Dataset Structure
```
dataset/
├── train/
│   ├── biodegradable/
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   ├── recyclable/
│   │   └── ...
│   └── non-biodegradable/
│       └── ...
└── validation/
    ├── biodegradable/
    ├── recyclable/
    └── non-biodegradable/
```

### Training Script

```python
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import tensorflowjs as tfjs

# Configuration
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 50
NUM_CLASSES = 3

# Data augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.7, 1.3],
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

# Load data
train_generator = train_datagen.flow_from_directory(
    'dataset/train',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    'dataset/validation',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# Transfer learning with MobileNetV2
base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# Build model
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(NUM_CLASSES, activation='softmax')
])

# Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-7)
]

# Train
print("🚀 Training phase 1: Feature extraction")
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=30,
    callbacks=callbacks
)

# Fine-tuning
print("🔥 Training phase 2: Fine-tuning")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_fine = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=30,
    callbacks=callbacks
)

# Evaluate
print("📊 Evaluating model...")
loss, accuracy = model.evaluate(val_generator)
print(f"✅ Validation Accuracy: {accuracy * 100:.2f}%")

# Save as TensorFlow.js
print("💾 Converting to TensorFlow.js...")
tfjs.converters.save_keras_model(model, './tfjs_model')
print("✅ Model saved to ./tfjs_model/")

# Copy to public folder
import shutil
shutil.copy('./tfjs_model/model.json', './public/models/model.json')
shutil.copy('./tfjs_model/group1-shard1of1.bin', './public/models/weights.bin')
print("🎉 Model ready in /public/models/")
```

### Create Metadata File

Create `public/models/metadata.json`:

```json
{
  "labels": [
    "biodegradable",
    "recyclable", 
    "non-biodegradable"
  ],
  "imageSize": 224,
  "framework": "tensorflow.js",
  "version": "1.0.0"
}
```

---

## 📊 Expected Performance

### Good Model Benchmarks
- **Training Accuracy**: 95-98%
- **Validation Accuracy**: 90-95%
- **Test Accuracy**: 88-92%
- **Inference Time**: <500ms on web
- **Model Size**: <10MB

### If Accuracy is Low

**Problem: <80% accuracy**
- ❌ Not enough training data
- ❌ Images too similar (same background/angle)
- ❌ Poor quality images

**Solution:**
- ✅ Add 100+ more images per class
- ✅ Increase data augmentation
- ✅ Include more diverse scenarios
- ✅ Clean dataset (remove mislabeled images)

**Problem: Model works in training but fails in real-world**
- ❌ Overfitting to training data
- ❌ Training images don't match real-world conditions

**Solution:**
- ✅ Add more validation data
- ✅ Take photos in real environments
- ✅ Include "dirty" and "crushed" items
- ✅ Test with images from different phones/cameras

---

## 🎯 Testing Your Model

Before deploying, test with these scenarios:

1. **Different Objects**
   - ✅ Apple core → biodegradable
   - ✅ Plastic bottle → recyclable
   - ✅ Battery → non-biodegradable

2. **Different Conditions**
   - ✅ Crushed can → still recyclable
   - ✅ Dirty paper → still biodegradable
   - ✅ Partially visible item → correct classification

3. **Edge Cases**
   - ✅ Mixed waste (plastic wrap + food)
   - ✅ Wet items
   - ✅ Items at weird angles
   - ✅ Low lighting

4. **Performance**
   - ✅ Classification time <2 seconds
   - ✅ Confidence score >80%
   - ✅ Works on mobile devices

---

## 🚀 Quick Test

Once your model is in `/public/models/`:

1. Run the app: `npm run dev`
2. Go to `/classify` page
3. Upload a test image
4. Check console for model loading logs
5. Verify classification results

**You should see:**
- ✅ "✅ Custom model loaded successfully" in console
- ✅ Fast classification (<2 seconds)
- ✅ Confidence score displayed
- ✅ Correct category prediction

---

## 📚 Resources

- **Teachable Machine**: https://teachablemachine.withgoogle.com/
- **TensorFlow.js Docs**: https://www.tensorflow.org/js
- **TrashNet Dataset**: https://github.com/garythung/trashnet
- **TACO Dataset**: http://tacodataset.org/
- **Kaggle Waste Dataset**: https://www.kaggle.com/datasets/techsash/waste-classification-data

---

## ❓ Troubleshooting

**Model won't load**
- Check file paths: `/public/models/model.json` must exist
- Verify all files are present: `model.json`, `weights.bin`, `metadata.json`
- Check browser console for errors

**Low accuracy**
- Add more training images (aim for 200+ per class)
- Increase training epochs to 75-100
- Enable data augmentation in Teachable Machine

**Slow performance**
- Model size >10MB? Re-export with lower quality
- Use MobileNet V2 (lightweight)
- Consider quantization for faster inference

**Wrong predictions**
- Review your training data quality
- Remove mislabeled images
- Add more diverse examples
- Test with different lighting/angles

---

Need help? Check `/public/models/README.md` for more details!
