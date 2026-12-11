import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
import serial
import serial.tools.list_ports
import time
from PIL import Image, ImageTk


# ============================================================
# CONFIGURATION
# ============================================================
CAMERA_ID = 0
DEFAULT_BAUDRATE = "115200"

MIN_AREA = 1000
SQUARE_TOLERANCE = 0.20
DETECTION_CONFIRM_FRAMES = 3
CLEAR_CONFIRM_FRAMES = 5

GREEN_LOW = np.array([35, 50, 40])
GREEN_HIGH = np.array([90, 255, 255])

RED_LOW_1 = np.array([0, 100, 80])
RED_HIGH_1 = np.array([10, 255, 255])
RED_LOW_2 = np.array([170, 100, 80])
RED_HIGH_2 = np.array([179, 255, 255])

YELLOW_LOW = np.array([18, 80, 80])
YELLOW_HIGH = np.array([35, 255, 255])

BLUE_LOW = np.array([95, 80, 50])
BLUE_HIGH = np.array([135, 255, 255])

COMMAND_MAP = {"RED": "H1", "YELLOW": "H2", "BLUE": "H3"}
DRAW_COLORS = {
    "RED": (0, 0, 255),
    "YELLOW": (0, 255, 255),
    "BLUE": (255, 0, 0),
}


# ============================================================
# IMAGE PROCESSING
# ============================================================
def is_square(contour):
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return False

    approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
    if len(approx) != 4 or not cv2.isContourConvex(approx):
        return False

    x, y, w, h = cv2.boundingRect(approx)
    if h == 0:
        return False

    return abs((w / float(h)) - 1.0) <= SQUARE_TOLERANCE


def detect_products(frame, kernel):
    """Return raw frame, annotated frame, detected color, command."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    green_mask = cv2.inRange(hsv, GREEN_LOW, GREEN_HIGH)
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)

    object_mask = cv2.bitwise_not(green_mask)
    object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_OPEN, kernel)
    object_mask = cv2.morphologyEx(object_mask, cv2.MORPH_CLOSE, kernel)

    red1 = cv2.inRange(hsv, RED_LOW_1, RED_HIGH_1)
    red2 = cv2.inRange(hsv, RED_LOW_2, RED_HIGH_2)

    color_masks = {
        "RED": cv2.bitwise_or(red1, red2),
        "YELLOW": cv2.inRange(hsv, YELLOW_LOW, YELLOW_HIGH),
        "BLUE": cv2.inRange(hsv, BLUE_LOW, BLUE_HIGH),
    }

    candidates = []

    for color, mask in color_masks.items():
        filtered = cv2.bitwise_and(mask, object_mask)
        filtered = cv2.morphologyEx(filtered, cv2.MORPH_OPEN, kernel)
        filtered = cv2.morphologyEx(filtered, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            filtered, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= MIN_AREA and is_square(contour):
                candidates.append((area, color, contour))

    annotated = frame.copy()

    if not candidates:
        cv2.putText(
            annotated, "NO PRODUCT DETECTED", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 0), 2
        )
        return frame, annotated, None, None

    # Classify the largest valid square product in the camera frame.
    area, color, contour = max(candidates, key=lambda item: item[0])
    command = COMMAND_MAP[color]

    x, y, w, h = cv2.boundingRect(contour)
    cv2.drawContours(annotated, [contour], -1, DRAW_COLORS[color], 3)
    cv2.rectangle(
        annotated, (x, y), (x + w, y + h), DRAW_COLORS[color], 2
    )
    cv2.putText(
        annotated, f"{command} - {color}", (x, max(28, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.85, DRAW_COLORS[color], 2
    )
    cv2.putText(
        annotated, f"AREA: {int(area)}", (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
    )

    return frame, annotated, color, command


# ============================================================
# APPLICATION
# ============================================================
class ColorSortingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("COLOR SORTING SYSTEM")
        self.root.geometry("1360x820")
        self.root.minsize(1000, 650)
        self.root.configure(bg="#edf1f5")

        self.cap = None
        self.ser = None
        self.running = False
        self.after_id = None
        self.kernel = np.ones((5, 5), np.uint8)

        # UART / COM controls.
        self.com_var = tk.StringVar()
        self.baud_var = tk.StringVar(value=DEFAULT_BAUDRATE)
        self.uart_status = tk.StringVar(value="UART: Disconnected")
        self.camera_status = tk.StringVar(value="Camera: Connecting...")

        # Detection state.
        self.candidate_command = None
        self.candidate_count = 0
        self.empty_count = 0
        self.armed = True
        self.last_sent_command = None

        # Classification counters.
        self.counts = {"RED": 0, "YELLOW": 0, "BLUE": 0}
        self.total_count = 0
        self.count_vars = {
            color: tk.StringVar(value="0") for color in self.counts
        }
        self.total_var = tk.StringVar(value="0")
        self.detect_var = tk.StringVar(value="Waiting for product")

        self._build_ui()
        self.refresh_ports()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # Camera starts automatically; no Start/Stop buttons.
        self.root.after(300, self.start_camera)

    # --------------------------------------------------------
    # USER INTERFACE
    # --------------------------------------------------------
    def _build_ui(self):
        header = tk.Frame(self.root, bg="#183153", height=58)
        header.pack(fill="x")
        header.pack_propagate(False)

        tk.Label(
            header, text="COLOR SORTING SYSTEM",
            bg="#183153", fg="white",
            font=("Segoe UI", 18, "bold")
        ).pack(side="left", padx=20, pady=10)

        tk.Label(
            header, textvariable=self.camera_status,
            bg="#183153", fg="#c8ddf5",
            font=("Segoe UI", 10, "bold")
        ).pack(side="right", padx=20)

        # Compact UART toolbar.
        toolbar = tk.Frame(self.root, bg="white", height=55)
        toolbar.pack(fill="x", padx=12, pady=(10, 8))
        toolbar.pack_propagate(False)

        tk.Label(
            toolbar, text="COM PORT", bg="white",
            font=("Segoe UI", 9, "bold")
        ).pack(side="left", padx=(12, 5))

        self.port_combo = ttk.Combobox(
            toolbar, textvariable=self.com_var,
            state="readonly", width=12
        )
        self.port_combo.pack(side="left", padx=4)

        ttk.Button(
            toolbar, text="Refresh", command=self.refresh_ports
        ).pack(side="left", padx=4)

        tk.Label(
            toolbar, text="BAUDRATE", bg="white",
            font=("Segoe UI", 9, "bold")
        ).pack(side="left", padx=(14, 5))

        self.baud_combo = ttk.Combobox(
            toolbar, textvariable=self.baud_var,
            state="readonly", width=10,
            values=["9600", "19200", "38400", "57600", "115200", "230400"]
        )
        self.baud_combo.pack(side="left", padx=4)

        self.uart_button = ttk.Button(
            toolbar, text="Connect UART", command=self.toggle_uart
        )
        self.uart_button.pack(side="left", padx=8)

        # Manual UART command test (H1 / H2 / H3).
        tk.Label(
            toolbar, text="TEST CMD", bg="white",
            font=("Segoe UI", 9, "bold")
        ).pack(side="left", padx=(14, 5))

        self.test_command_var = tk.StringVar(value="H1")
        self.test_command_entry = ttk.Entry(
            toolbar, textvariable=self.test_command_var, width=7
        )
        self.test_command_entry.pack(side="left", padx=4)
        self.test_command_entry.bind("<Return>", self.send_test_command)

        ttk.Button(
            toolbar, text="Send Test", command=self.send_test_command
        ).pack(side="left", padx=5)

        tk.Label(
            toolbar, textvariable=self.uart_status,
            bg="white", fg="#31516f",
            font=("Segoe UI", 9, "bold")
        ).pack(side="right", padx=14)

        # Two live image panels.
        images = tk.Frame(self.root, bg="#edf1f5")
        images.pack(fill="both", expand=True, padx=12, pady=4)
        images.grid_columnconfigure(0, weight=1, uniform="image")
        images.grid_columnconfigure(1, weight=1, uniform="image")
        images.grid_rowconfigure(0, weight=1)

        self.real_panel, self.real_label = self._make_image_panel(
            images, "REAL CAMERA"
        )
        self.real_panel.grid(
            row=0, column=0, sticky="nsew", padx=(0, 6)
        )

        self.detect_panel, self.detect_label = self._make_image_panel(
            images, "DETECT IMAGE"
        )
        self.detect_panel.grid(
            row=0, column=1, sticky="nsew", padx=(6, 0)
        )

        # Classification counters.
        count_frame = tk.Frame(self.root, bg="white")
        count_frame.pack(fill="x", padx=12, pady=(8, 12))

        tk.Label(
            count_frame, text="CLASSIFIED PRODUCTS",
            bg="white", fg="#183153",
            font=("Segoe UI", 11, "bold")
        ).pack(anchor="w", padx=14, pady=(10, 5))

        cards = tk.Frame(count_frame, bg="white")
        cards.pack(fill="x", padx=10, pady=(0, 10))

        self._make_count_card(cards, "RED  |  H1", "RED", "#ffe4e4")
        self._make_count_card(cards, "YELLOW  |  H2", "YELLOW", "#fff4cc")
        self._make_count_card(cards, "BLUE  |  H3", "BLUE", "#dcecff")
        self._make_total_card(cards)

        tk.Label(
            self.root, textvariable=self.detect_var,
            bg="#edf1f5", fg="#526174",
            font=("Segoe UI", 10, "bold")
        ).pack(pady=(0, 8))

    def _make_image_panel(self, parent, title):
        panel = tk.Frame(parent, bg="#17212f", bd=1, relief="solid")

        tk.Label(
            panel, text=title, bg="#17212f", fg="white",
            font=("Segoe UI", 11, "bold")
        ).pack(fill="x", padx=10, pady=8)

        image_label = tk.Label(
            panel, bg="#0b111a", fg="white",
            text="Waiting for camera...",
            font=("Segoe UI", 12)
        )
        image_label.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        return panel, image_label

    def _make_count_card(self, parent, title, color, bg):
        card = tk.Frame(parent, bg=bg, bd=1, relief="solid")
        card.pack(side="left", fill="both", expand=True, padx=4)

        tk.Label(
            card, text=title, bg=bg, fg="#26364a",
            font=("Segoe UI", 10, "bold")
        ).pack(pady=(8, 2))

        tk.Label(
            card, textvariable=self.count_vars[color],
            bg=bg, fg="#17212f",
            font=("Segoe UI", 23, "bold")
        ).pack(pady=(0, 8))

    def _make_total_card(self, parent):
        card = tk.Frame(parent, bg="#e5eaf0", bd=1, relief="solid")
        card.pack(side="left", fill="both", expand=True, padx=4)

        tk.Label(
            card, text="TOTAL", bg="#e5eaf0", fg="#26364a",
            font=("Segoe UI", 10, "bold")
        ).pack(pady=(8, 2))

        tk.Label(
            card, textvariable=self.total_var,
            bg="#e5eaf0", fg="#17212f",
            font=("Segoe UI", 23, "bold")
        ).pack(pady=(0, 8))

    # --------------------------------------------------------
    # UART
    # --------------------------------------------------------
    def refresh_ports(self):
        ports = [p.device for p in serial.tools.list_ports.comports()]
        self.port_combo["values"] = ports

        if ports and self.com_var.get() not in ports:
            self.com_var.set(ports[0])
        elif not ports:
            self.com_var.set("")

    def toggle_uart(self):
        if self.ser is not None and self.ser.is_open:
            try:
                self.ser.close()
            except serial.SerialException:
                pass

            self.ser = None
            self.uart_status.set("UART: Disconnected")
            self.uart_button.configure(text="Connect UART")
            return

        port = self.com_var.get().strip()
        if not port:
            messagebox.showwarning("UART", "Please select a COM port.")
            return

        try:
            self.ser = serial.Serial(
                port, int(self.baud_var.get()), timeout=0.1
            )
            time.sleep(2)
            self.uart_status.set(
                f"UART: Connected - {port} @ {self.baud_var.get()}"
            )
            self.uart_button.configure(text="Disconnect UART")
        except (ValueError, serial.SerialException) as exc:
            self.ser = None
            messagebox.showerror("UART connection error", str(exc))
            self.uart_status.set("UART: Connection failed")

    def send_uart(self, command):
        if self.ser is None or not self.ser.is_open:
            return

        try:
            self.ser.write((command + "\n").encode("ascii"))
            self.ser.flush()
            print("UART SEND:", repr(command + "\n"))
        except serial.SerialException as exc:
            self.uart_status.set("UART: Send error")
            print("UART error:", exc)

    def send_test_command(self, event=None):
        command = self.test_command_var.get().strip().upper()

        if command not in ("H1", "H2", "H3"):
            messagebox.showwarning(
                "Invalid command",
                "Only H1, H2 or H3 is accepted."
            )
            self.test_command_entry.focus_set()
            self.test_command_entry.selection_range(0, tk.END)
            return

        if self.ser is None or not self.ser.is_open:
            messagebox.showwarning(
                "UART disconnected",
                "Please select a COM port and connect UART first."
            )
            return

        self.send_uart(command)
        self.detect_var.set(f"MANUAL TEST COMMAND SENT: {command}")

    # --------------------------------------------------------
    # CAMERA
    # --------------------------------------------------------
    def start_camera(self):
        self.cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_DSHOW)

        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            self.camera_status.set("Camera: Not found")
            self.real_label.configure(text="Cannot open camera")
            self.detect_label.configure(text="Cannot open camera")
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self.running = True
        self.camera_status.set(f"Camera: Connected (ID {CAMERA_ID})")
        self.update_frame()

    # --------------------------------------------------------
    # PRODUCT EVENT / COUNTING
    # --------------------------------------------------------
    def process_detection_state(self, color, command):
        if command is None:
            self.candidate_command = None
            self.candidate_count = 0
            self.empty_count += 1

            if self.empty_count >= CLEAR_CONFIRM_FRAMES:
                self.armed = True
                self.last_sent_command = None

            return

        self.empty_count = 0

        if command == self.candidate_command:
            self.candidate_count += 1
        else:
            self.candidate_command = command
            self.candidate_count = 1

        if self.candidate_count < DETECTION_CONFIRM_FRAMES:
            return

        # Count and send only once for each confirmed product event.
        if self.armed or command != self.last_sent_command:
            self.counts[color] += 1
            self.total_count += 1

            self.count_vars[color].set(str(self.counts[color]))
            self.total_var.set(str(self.total_count))

            self.send_uart(command)

            self.last_sent_command = command
            self.armed = False
            self.detect_var.set(
                f"CLASSIFIED: {color}  |  UART: {command}"
            )

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------
    def show_image(self, label, frame):
        panel_w = max(320, label.winfo_width())
        panel_h = max(220, label.winfo_height())

        h, w = frame.shape[:2]
        scale = min(panel_w / w, panel_h / h)
        size = (max(1, int(w * scale)), max(1, int(h * scale)))

        resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        label.configure(image=photo, text="")
        label.image = photo

    def update_frame(self):
        if not self.running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.camera_status.set("Camera: Frame read error")
            self.after_id = self.root.after(100, self.update_frame)
            return

        # Mirror both views. Remove this line if the camera should not mirror.
        frame = cv2.flip(frame, 1)

        raw_frame, detect_frame, color, command = detect_products(
            frame, self.kernel
        )

        self.process_detection_state(color, command)

        if command is None:
            self.detect_var.set("Waiting for product...")
        else:
            self.detect_var.set(f"DETECTED: {color}  |  {command}")

        self.show_image(self.real_label, raw_frame)
        self.show_image(self.detect_label, detect_frame)

        self.after_id = self.root.after(20, self.update_frame)

    # --------------------------------------------------------
    # EXIT
    # --------------------------------------------------------
    def on_close(self):
        self.running = False

        if self.after_id is not None:
            try:
                self.root.after_cancel(self.after_id)
            except tk.TclError:
                pass

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        if self.ser is not None:
            try:
                if self.ser.is_open:
                    self.ser.close()
            except serial.SerialException:
                pass

        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = ColorSortingApp(root)
    root.mainloop()
