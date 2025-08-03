import cv2
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk

def detect_faces(image_path):
    # Load Haar cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Read image
    img = cv2.imread(image_path)
    if img is None:
        print("Failed to load image.")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    # Draw rectangles
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

    # Convert to RGB (OpenCV uses BGR)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Show result in a new window using Tkinter
    result_window = tk.Toplevel()
    result_window.title("Detected Faces")

    img_pil = Image.fromarray(img_rgb)
    img_tk = ImageTk.PhotoImage(img_pil)

    label = tk.Label(result_window, image=img_tk)
    label.image = img_tk
    label.pack()

def open_file():
    filepath = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.png;*.jpeg")])
    if filepath:
        detect_faces(filepath)

# Setup main window
root = tk.Tk()
root.title("Face Detection App")
root.geometry("300x150")

btn = tk.Button(root, text="Select Image", command=open_file, font=("Arial", 14))
btn.pack(pady=40)

root.mainloop()
