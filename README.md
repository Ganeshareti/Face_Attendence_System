# Face Attendance System

A Python-based face recognition attendance system using **OpenCV** and **DeepFace**.

## Features

- **Real-time Face Detection**: Uses Haar Cascades for fast face detection.
- **Accurate Recognition**: Utilizes DeepFace with the VGG-Face model for state-of-the-art face recognition.
- **Automated Attendance**: Logs recognized faces and timestamps into a CSV file (e.g., `2024-05-21.csv`).
- **Dynamic Encoding**: Loads face images from a `photos` directory at startup.

## Prerequisites

- Python 3.x
- Webcam

## Installation

1.  **Clone the repository** (if applicable) or download the source code.
2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Setup

1.  **Create a Photos Directory**:
    Ensure you have a folder named `photos` in the project root (or update the `photo_folder` path in `main.py`).

2.  **Add Reference Images**:
    - Place clear images of the people you want to recognize in the `photos` folder.
    - Format: `Name_Surname.jpg` (or `.png`). The system will use the filename (replacing underscores with spaces) as the person's name.

    Example:
    - `John_Doe.jpg` -> Recognized as "John Doe"

## Usage

1.  **Run the System**:
    ```bash
    python main.py
    ```

2.  **Operation**:
    - The webcam feed will open.
    - The system will load face encodings from the `photos` folder (this may take a moment).
    - Recognized faces will be labeled with their name.
    - Unknown faces will be labeled "Unknown".
    - Attendance is marked only once per session for each person.

3.  **Exit**:
    - Press **'q'** to quit the application.

## Notes

- **First Run**: DeepFace will download the VGG-Face model weights (~580MB) on the first run. This requires an internet connection and may take some time.
- **Performance**: For better performance, ensure good lighting. The system uses Haar Cascades for detection speed and DeepFace for recognition accuracy.
