# 🚁 Aerial Perception: UAV Reconnaissance & Defense Pipeline

Welcome to **Aerial Perception**! If you are a beginner interested in drones (UAVs), computer vision, or Raspberry Pi projects, you are in the right place. 

This project is an **end-to-end vision pipeline** that allows a drone to "see" and detect objects (like pedestrians, cars, and buses) from the air in real-time. It uses a camera connected to a Raspberry Pi, processes the video feed using an AI model (YOLOv8), and sends the detection data directly to the drone's flight controller using a communication protocol called MAVLink.

---

## 🌟 What Does This Project Do?

Imagine a drone flying over a city or a field. With this project, the drone can:
1. **Look** at the ground using a Raspberry Pi camera.
2. **Detect** objects (like cars, trucks, people, and bicycles) using artificial intelligence.
3. **Locate** where those objects are using its GPS.
4. **Communicate** that information back to the drone's brain (the Flight Controller) or a ground station in real-time.

---

## 🏗️ Project Structure

Here is a simple breakdown of what each file and folder in this project does:

```text
aerial-perception/
│
├── configs/                  # Configuration files (like rules for how the AI should train)
├── scripts/                  # Helpful scripts (e.g., to download the image datasets)
├── aerial-perception-venv/   # The Python virtual environment (keeps our packages safe and separate)
│
├── detector.py               # 🧠 The AI Brain: Loads the YOLOv8 model and finds objects in images.
├── mavlink_emitter.py        # 📡 The Communicator: Talks to the drone's flight controller (sends GPS & detections).
├── run_onboard.py            # 🚀 The Main Script: The script you run on the Raspberry Pi to start everything.
├── train.py                  # 🏋️ The Gym: Script used to train or fine-tune the AI model on your computer.
│
├── requirements.txt          # 📦 List of software packages needed for your main computer (for training).
├── requirements_pi.txt       # 🍓 List of software packages needed ONLY for the Raspberry Pi.
├── .gitignore                # Tells Git which files to ignore.
└── README.md                 # 📖 The file you are reading right now!
```

---

## 🧩 How It Works (The Architecture)

1. **Camera Feed**: The Raspberry Pi camera captures a video frame.
2. **YOLOv8 OnnxDetector (`detector.py`)**: The frame is passed to an AI model (YOLOv8) which has been optimized (converted to ONNX format) to run fast on a small computer like a Raspberry Pi.
3. **MAVLinkEmitter (`mavlink_emitter.py`)**: Once an object is detected, this script packages the object's name, confidence score, and current GPS location.
4. **Flight Controller**: The packaged data is sent to the drone's flight controller (like Pixhawk) so the drone knows what it's looking at.

---

## 🚀 Getting Started for Beginners

Follow these steps to get the project running!

### Phase 1: Training the AI (On your PC/Laptop)

Before putting this on a drone, the AI needs to learn what objects look like from the air. We use the **VisDrone** dataset for this.

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Download the Dataset**:
   ```bash
   bash scripts/download_visdrone.sh
   ```
3. **Train the Model**:
   ```bash
   python train.py --model yolov8n.pt --data configs/visdrone_finetune.yaml --epochs 100
   ```
   *This takes a while! Once done, it will give you a `.pt` file (the trained brain).*
4. **Export for Raspberry Pi**:
   Convert the brain into a format the Pi can read quickly (ONNX):
   ```bash
   yolo export model=runs/detect/train/weights/best.pt format=onnx int8=True simplify=True imgsz=640
   ```

### Phase 2: Running on the Drone (On the Raspberry Pi)

Now, move your exported `.onnx` model to your Raspberry Pi.

1. **Setup the Raspberry Pi**:
   Install the necessary packages:
   ```bash
   pip install -r requirements_pi.txt
   ```
2. **Connect to Flight Controller**:
   Connect your Raspberry Pi to your Pixhawk flight controller using a serial UART cable (TX/RX pins).
3. **Start the Vision Pipeline**:
   Run the main script to start detecting!
   ```bash
   python run_onboard.py --model best.onnx --source 0 --mavlink /dev/ttyAMA0,57600
   ```

---

## 🤝 Contributing & Next Steps

This project is a great starting point for aerial computer vision! As a next step, we are looking to add **object tracking** (so the drone remembers a car across multiple frames instead of detecting it as a new car every time).

Happy flying and coding! 🚁✨
