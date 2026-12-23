import tkinter as tk
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from neuralnetwork.forward import forward


# Load trained parameters
model_path = Path(__file__).parent / "model.npz"

with np.load(model_path) as model:
    parameters = (
        model["W1"], model["b1"],
        model["W2"], model["b2"],
        model["W3"], model["b3"]
    )


# Configuration
CANVAS_SIZE = 400
BRUSH_SIZE = 24

BACKGROUND = "#10121a"
PANEL = "#1b1e2b"
ACCENT = "#8b5cf6"
WHITE = "#ffffff"
MUTED = "#9298ad"
GREEN = "#34d399"


class DigitRecognizer:

    def __init__(self, root):
        self.root = root

        root.title("Digit recognition")
        root.configure(bg=BACKGROUND)
        root.resizable(False, False)

        self.last_x = None
        self.last_y = None

        self.image = Image.new(
            "L",
            (CANVAS_SIZE, CANVAS_SIZE),
            0
        )

        self.image_draw = ImageDraw.Draw(self.image)

        # Title
        tk.Label(
            root,
                text="Digit Recognition",
            font=("Segoe UI", 28, "bold"),
            bg=BACKGROUND,
            fg=WHITE
        ).pack(pady=(20, 0))

        tk.Label(
            root,
            text="Handwritten digit recognition - Built with NumPy",
            font=("Segoe UI", 11),
            bg=BACKGROUND,
            fg=MUTED
        ).pack(pady=(0, 20))

        main = tk.Frame(root, bg=BACKGROUND)
        main.pack(padx=25, pady=(0, 25))

        # Left panel
        left = tk.Frame(main, bg=BACKGROUND)
        left.grid(row=0, column=0, padx=(0, 25))

        tk.Label(
            left,
            text="Draw a digit",
            font=("Segoe UI", 14, "bold"),
            bg=BACKGROUND,
            fg=WHITE
        ).pack(pady=8)

        self.canvas = tk.Canvas(
            left,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="black",
            highlightthickness=2,
            highlightbackground=ACCENT,
            cursor="crosshair"
        )

        self.canvas.pack()

        self.canvas.bind("<Button-1>", self.draw)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.release)

        # Buttons
        buttons = tk.Frame(left, bg=BACKGROUND)
        buttons.pack(pady=15)

        tk.Button(
            buttons,
            text="Predict",
            command=self.predict,
            font=("Segoe UI", 12, "bold"),
            bg=ACCENT,
            fg=WHITE,
            relief="flat",
            width=15,
            cursor="hand2"
        ).pack(side="left", padx=5)

        tk.Button(
            buttons,
            text="Clear",
            command=self.clear,
            font=("Segoe UI", 12, "bold"),
            bg=PANEL,
            fg=WHITE,
            relief="flat",
            width=15,
            cursor="hand2"
        ).pack(side="left", padx=5)

        # Right panel
        right = tk.Frame(main, bg=PANEL)
        right.grid(row=0, column=1, sticky="ns")

        tk.Label(
            right,
            text="Prediction",
            font=("Segoe UI", 14, "bold"),
            bg=PANEL,
            fg=WHITE
        ).pack(pady=(12, 0))

        self.prediction = tk.Label(
            right,
            text="?",
            font=("Segoe UI", 48, "bold"),
            bg=PANEL,
            fg=GREEN
        )
        self.prediction.pack()

        self.confidence = tk.Label(
            right,
            text="Draw something to begin",
            font=("Segoe UI", 10),
            bg=PANEL,
            fg=MUTED
        )
        self.confidence.pack(pady=(0, 12))

        # Probability bars
        self.bars = []
        self.percentages = []

        for digit in range(10):

            row = tk.Frame(right, bg=PANEL)
            row.pack(padx=20, pady=2)

            tk.Label(
                row,
                text=str(digit),
                font=("Consolas", 12, "bold"),
                bg=PANEL,
                fg=WHITE,
                width=2
            ).pack(side="left")

            bar = tk.Canvas(
                row,
                width=180,
                height=13,
                bg="#303448",
                highlightthickness=0
            )
            bar.pack(side="left", padx=8)

            percentage = tk.Label(
                row,
                text="0.0%",
                font=("Consolas", 10),
                bg=PANEL,
                fg=MUTED,
                width=7
            )
            percentage.pack(side="left")

            self.bars.append(bar)
            self.percentages.append(percentage)

        # Preprocessed image preview
        tk.Label(
            right,
            text="Neural network input — 28 × 28",
            font=("Segoe UI", 10),
            bg=PANEL,
            fg=MUTED
        ).pack(pady=(12, 5))

        self.preview = tk.Label(
            right,
            bg="black"
        )
        self.preview.pack(pady=(0, 12))

        self.show_preview(Image.new("L", (28, 28), 0))

        # Keyboard shortcuts
        root.bind("<Return>", lambda event: self.predict())
        root.bind("<space>", lambda event: self.clear())

    def draw(self, event):

        x, y = event.x, event.y
        r = BRUSH_SIZE // 2

        if self.last_x is not None:

            self.canvas.create_line(
                self.last_x, self.last_y,
                x, y,
                fill="white",
                width=BRUSH_SIZE,
                capstyle=tk.ROUND
            )

            self.image_draw.line(
                (self.last_x, self.last_y, x, y),
                fill=255,
                width=BRUSH_SIZE
            )

        self.canvas.create_oval(
            x-r, y-r, x+r, y+r,
            fill="white",
            outline="white"
        )

        self.image_draw.ellipse(
            (x-r, y-r, x+r, y+r),
            fill=255
        )

        self.last_x = x
        self.last_y = y

    def release(self, event):
        self.last_x = None
        self.last_y = None

        # Automatically predict after each stroke
        self.predict()

    def preprocess(self):

        # Find the bounding box of the digit
        bbox = self.image.getbbox()

        if bbox is None:
            return None

        digit = self.image.crop(bbox)

        # Preserve the aspect ratio
        width, height = digit.size
        scale = 20 / max(width, height)

        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))

        digit = digit.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS
        )

        # Place digit on a 28x28 black image
        result = Image.new("L", (28, 28), 0)

        x = (28 - new_width) // 2
        y = (28 - new_height) // 2

        result.paste(digit, (x, y))

        # Center using the center of mass
        pixels = np.asarray(result, dtype=np.float32)

        rows, columns = np.indices(pixels.shape)
        total = pixels.sum()

        if total == 0:
            return None

        center_x = (columns * pixels).sum() / total
        center_y = (rows * pixels).sum() / total

        shift_x = round(13.5 - center_x)
        shift_y = round(13.5 - center_y)

        centered = Image.new("L", (28, 28), 0)
        centered.paste(result, (shift_x, shift_y))

        self.show_preview(centered)

        # Normalize and flatten
        X = np.asarray(centered, dtype=np.float32) / 255.0

        return X.reshape(784, 1)

    def predict(self):

        X = self.preprocess()

        if X is None:
            return

        _, _, A3, _, _ = forward(X, *parameters)

        probabilities = A3.flatten()

        predicted_digit = int(np.argmax(probabilities))
        confidence = probabilities[predicted_digit] * 100

        self.prediction.config(text=str(predicted_digit))

        self.confidence.config(
            text=f"Confidence: {confidence:.2f}%"
        )

        for i, probability in enumerate(probabilities):

            bar = self.bars[i]
            bar.delete("all")

            color = GREEN if i == predicted_digit else ACCENT

            bar.create_rectangle(
                0, 0,
                180 * probability, 13,
                fill=color,
                outline=""
            )

            self.percentages[i].config(
                text=f"{probability * 100:.1f}%",
                fg=color
            )

    def show_preview(self, image):

        preview = image.resize(
            (84, 84),
            Image.Resampling.NEAREST
        )

        self.preview_image = ImageTk.PhotoImage(preview)

        self.preview.config(image=self.preview_image)

    def clear(self):

        self.canvas.delete("all")

        self.image = Image.new(
            "L",
            (CANVAS_SIZE, CANVAS_SIZE),
            0
        )

        self.image_draw = ImageDraw.Draw(self.image)

        self.last_x = None
        self.last_y = None

        self.prediction.config(text="?")
        self.confidence.config(text="Draw something to begin")

        for bar, percentage in zip(
            self.bars, self.percentages
        ):
            bar.delete("all")
            percentage.config(text="0.0%", fg=MUTED)

        self.show_preview(Image.new("L", (28, 28), 0))


if __name__ == "__main__":
    root = tk.Tk()
    app = DigitRecognizer(root)
    root.mainloop()