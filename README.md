
# Face Detection with Haar Cascades



## Aim

To write a Python program using OpenCV to perform the following image manipulations:

i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above
- OpenCV library (`opencv-python`)
- NumPy library (`numpy`)
- Matplotlib library (`matplotlib`)
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) Load and Display Images

- Step 1: Import necessary packages: `numpy`, `cv2`, `matplotlib.pyplot`
- Step 2: Load grayscale images using `cv2.imread()` with flag `0`
- Step 3: Display images using `plt.imshow()` with `cmap='gray'`

### II) Load Haar Cascade Classifiers

- Step 1: Load face and eye cascade XML files.
- Step 2: Load the profile-face cascade for detecting side faces.

### III) Perform Face Detection in Images

- Step 1: Define a function `detect_face()` that copies the input image.
- Step 2: Use `face_cascade.detectMultiScale()` to detect faces.
- Step 3: Draw white rectangles around detected faces with thickness 10.
- Step 4: Return the processed image with rectangles.

### IV) Perform Eye Detection in Images

- Step 1: Define a function `detect_eyes()` that copies the input image.
- Step 2: Use `eye_cascade.detectMultiScale()` to detect eyes.
- Step 3: Draw white rectangles around detected eyes with thickness 10.
- Step 4: Return the processed image with rectangles.

### V) Display Detection Results on Images

- Step 1: Call `detect_face()` or `detect_eyes()` on loaded images.
- Step 2: Use `plt.imshow()` with `cmap='gray'` to display images with detected regions highlighted.
- Step 3: Use `adj_detect_face()` to detect frontal and side faces in group photos.

### VI) Perform Face Detection on Real-Time Webcam Video

- Step 1: Capture video from webcam using `cv2.VideoCapture(0)`.
- Step 2: Loop to continuously read frames from webcam.
- Step 3: Apply `detect_face()` function on each frame.
- Step 4: Display the video frame with rectangles around detected faces.
- Step 5: Exit loop and close windows when ESC key (key code 27) is pressed.
- Step 6: Release video capture and destroy all OpenCV windows.

## Program

```python
import numpy as np
import cv2
import matplotlib.pyplot as plt

# ==========================================
# I) Load and Display Images
# ==========================================

with_glass = cv2.imread("with_glass.jpg", 0)
with_out_glass = cv2.imread("without_glass.jpg", 0)
group_photo = cv2.imread("group_photo.jpg", 0)

if with_glass is None or with_out_glass is None or group_photo is None:
    raise IOError("Check whether all three image files are in the working directory.")

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(with_glass, cmap="gray")
plt.title("With Glass")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(with_out_glass, cmap="gray")
plt.title("Without Glass")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(group_photo, cmap="gray")
plt.title("Group Photo")
plt.axis("off")

plt.show()


# ==========================================
# II) Load Haar Cascade Classifiers
# ==========================================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

profile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_profileface.xml"
)

if face_cascade.empty() or eye_cascade.empty() or profile_cascade.empty():
    raise IOError("Unable to load Haar Cascade XML files.")


# ==========================================
# III) Perform Face Detection in Images
# ==========================================

def detect_face(img):
    face_img = img.copy()

    if len(face_img.shape) == 3:
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_img

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(
            face_img,
            (x, y),
            (x + w, y + h),
            255 if len(face_img.shape) == 2 else (0, 255, 0),
            10
        )

    return face_img


# Face detection with glasses
result = detect_face(with_glass)
plt.imshow(result, cmap="gray")
plt.title("Face Detection - With Glass")
plt.axis("off")
plt.show()

# Face detection without glasses
result = detect_face(with_out_glass)
plt.imshow(result, cmap="gray")
plt.title("Face Detection - Without Glass")
plt.axis("off")
plt.show()

# Face detection in group photo
result = detect_face(group_photo)
plt.imshow(result, cmap="gray")
plt.title("Face Detection - Group Photo")
plt.axis("off")
plt.show()


# ==========================================
# Additional Face Detection for Side Faces
# ==========================================

def adj_detect_face(img):
    face_img = img.copy()

    if len(face_img.shape) == 3:
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_img

    frontal_faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    profile_faces = profile_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=4
    )

    flipped_gray = cv2.flip(gray, 1)

    flipped_faces = profile_cascade.detectMultiScale(
        flipped_gray,
        scaleFactor=1.3,
        minNeighbors=4
    )

    for (x, y, w, h) in frontal_faces:
        cv2.rectangle(
            face_img,
            (x, y),
            (x + w, y + h),
            255 if len(face_img.shape) == 2 else (0, 255, 0),
            10
        )

    for (x, y, w, h) in profile_faces:
        cv2.rectangle(
            face_img,
            (x, y),
            (x + w, y + h),
            255 if len(face_img.shape) == 2 else (0, 255, 0),
            10
        )

    image_width = gray.shape[1]

    for (x, y, w, h) in flipped_faces:
        original_x = image_width - x - w

        cv2.rectangle(
            face_img,
            (original_x, y),
            (original_x + w, y + h),
            255 if len(face_img.shape) == 2 else (0, 255, 0),
            10
        )

    return face_img


# Detect frontal and side faces in group photo
result = adj_detect_face(group_photo)

plt.imshow(result, cmap="gray")
plt.title("Frontal and Side Face Detection")
plt.axis("off")
plt.show()


# ==========================================
# IV) Perform Eye Detection in Images
# ==========================================

def detect_eyes(img):
    face_img = img.copy()

    if len(face_img.shape) == 3:
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_img

    eyes = eye_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    for (x, y, w, h) in eyes:
        cv2.rectangle(
            face_img,
            (x, y),
            (x + w, y + h),
            255 if len(face_img.shape) == 2 else (0, 255, 0),
            10
        )

    return face_img


# Eye detection with glasses
result = detect_eyes(with_glass)
plt.imshow(result, cmap="gray")
plt.title("Eye Detection - With Glass")
plt.axis("off")
plt.show()

# Eye detection without glasses
result = detect_eyes(with_out_glass)
plt.imshow(result, cmap="gray")
plt.title("Eye Detection - Without Glass")
plt.axis("off")
plt.show()

# Eye detection in group photo
result = detect_eyes(group_photo)
plt.imshow(result, cmap="gray")
plt.title("Eye Detection - Group Photo")
plt.axis("off")
plt.show()


# ==========================================
# VI) Perform Face Detection on Real-Time Webcam Video
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise IOError("Cannot access webcam.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Unable to read frame from webcam.")
        break

    frame = detect_face(frame)

    cv2.imshow("Video Face Detection", frame)

    c = cv2.waitKey(1)

    if c == 27:
        break

cap.release()
cv2.destroyAllWindows()
```

## Developed By

**Name:** Varun A  
**Register Number:** 212224240178

## Output

### Original grayscale images are loaded and displayed.

<img width="1137" height="201" alt="image" src="https://github.com/user-attachments/assets/c79144ed-0d99-40ea-9a25-6217ed560cf9" />

### Face detection is performed on images with and without glasses.

<img width="752" height="700" alt="image" src="https://github.com/user-attachments/assets/4f775b2d-b354-4e6f-a044-c923e72a9a82" />

### Frontal and side-face detection is performed using Haar Cascade classifiers.

<img width="532" height="172" alt="image" src="https://github.com/user-attachments/assets/ae0671f7-c3f0-448a-9435-441c0ffaf30b" />

### Eyes are detected and highlighted in the images.

<img width="872" height="703" alt="image" src="https://github.com/user-attachments/assets/046973b0-4946-418c-aec5-9aa833943812" />

### Real-time webcam video displays rectangles around detected faces.
<img width="775" height="627" alt="image" src="https://github.com/user-attachments/assets/8104069b-a44a-418b-8720-2a2f500d042f" />

## Result

Thus, face detection and eye detection were successfully performed using Haar Cascade Classifiers in OpenCV. ROI and face detection were demonstrated on static images, including group photos, and real-time face detection was performed using a webcam.
