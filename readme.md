# Image Analysis 2
This class project solves parking lot occupancy analysis using various computer vision techniques, such as:

- Edge Detection, HOG, Haar, LBP (features + Random Forest)
- Fully Connected Neural Networks
- Convolutional Neural Networks
- Transfer Learning with Pre-trained CNN Models
- Object Detection Models (own YOLO, pretrained COCO SSD and Faster R-CNN)
- Vision Transformers (ViT)

It also includes data augmentation with transforms, and GANs that generate extra occupied-spot images.

Each spot is classified by the selected models and the result is their majority vote, helped by the vehicle detectors.

## Repository Structure
- `main.py`: Asks which classifiers and vehicle detectors to use, classifies every parking spot in the test images and prints accuracy / F1 per model. Display options and thresholds are at the top of the file.
- `classifiers.py`: All spot classifiers (classical + neural) and vehicle detectors behind one interface, each with the preprocessing its model was trained with.
- `utils.py`: Parking map / label loading, spot extraction and drawing.
- `models/`: Network architectures:
  - `fully_connected.py` (exercise 2), `cnn.py` (exercise 3), `vision_transformer.py` (exercise 6), `gan.py` (exercise 7).
- `training/`: Notebooks that train the spot classifiers; `training/yolo/` trains the YOLO vehicle detector.
- `generation/`: GAN notebooks that generate images into `data/GAN_generated/full/` (not used for training automatically, copy them into `data/train_images/full/` for that).
- `trained/`: Trained weights, written by the notebooks.
- `examples/`: Example outputs.

## Data
```
data/
├── parking_map_python.txt     # 56 spots, 4 corners each
├── test_images/               # testN.jpg + testN.txt (one 0/1 per spot)
├── train_images/{free,full}/  # spot crops for classifier training
├── GAN_train/full/            # occupied-spot crops for GAN training
├── GAN_generated/full/        # GAN output
└── YOLO_train/                # NN.jpg + NN.txt (YOLO labels)
```

## Running
Made with Python 3.15 (older versions not tested).
```
pip install -r requirements.txt
python main.py
```
With `SHOW = True` each test image opens in a window, press a key to go to the next one. SSD and Faster R-CNN weights are downloaded on first use.

Run the notebooks from their own folder, the paths in them are relative.

## Showcase
![showcase](examples/example.png)
