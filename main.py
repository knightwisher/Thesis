import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk
import time
import os
import ctypes
import json
import threading
from eyetrax import GazeEstimator
from eyetrax.calibration import (
    run_9_point_calibration,
    run_5_point_calibration,
    run_lissajous_calibration
)
from scipy.stats import gaussian_kde
import pandas as pd
from datetime import datetime
import uuid
import openpyxl
from openpyxl import Workbook



class TransparentDotOverlay:
    def __init__(self, width, height):
        self.root = tk.Tk()
        self.root.attributes('-topmost', True)
        self.root.overrideredirect(True)
        self.root.geometry(f"{width}x{height}+0+0")
        self.root.configure(bg='white')
        self.root.attributes('-transparentcolor', 'white')  

        hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
        styles = ctypes.windll.user32.GetWindowLongW(hwnd, -20)
        ctypes.windll.user32.SetWindowLongW(hwnd, -20, styles | 0x80000 | 0x20)

        self.canvas = tk.Canvas(self.root, width=width, height=height, bg='white', highlightthickness=0)
        self.canvas.pack()

        self.dot_radius = 8
        self.dot = self.canvas.create_oval(-10, -10, -5, -5, fill='red', outline='')
        self.canvas.itemconfigure(self.dot, state='hidden') # krivw live koukida
        self.root.update()

    def update_dot(self, x, y):
        r = self.dot_radius
        self.canvas.coords(self.dot, x - r, y - r, x + r, y + r)
        self.root.update_idletasks()

    def blink_dot(self, x, y, times=4, delay=200, radius=15, log_callback=None):
        """Κάνει μια κουκίδα να αναβοσβήνει στο σημείο (x, y)"""
        # Δημιουργία προσωρινής κουκίδας
        temp_circle = self.canvas.create_oval(
            x - radius, y - radius, 
            x + radius, y + radius, 
            fill='red', outline='darkred', width=2
        )
        
        for _ in range(times):
            self.canvas.itemconfigure(temp_circle, state='normal')
            self.root.update()
            self.root.after(delay)
            self.canvas.itemconfigure(temp_circle, state='hidden')
            self.root.update()
            self.root.after(delay)

        if log_callback:
            log_callback(x, y)  # Καλεί το callback με τις συντεταγμένες
            
        # Διαγραφή της προσωρινής κουκίδας
        self.canvas.delete(temp_circle)
            
    def close(self):
        self.root.destroy()
    

def get_active_window_title():
    try:
        import win32gui
        return win32gui.GetWindowText(win32gui.GetForegroundWindow())
    except ImportError:
        return None

def load_gaze_memory(file_path):
    if os.path.exists(file_path):
        try:
            with open(file_path, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError:
            print(f"Error decoding {file_path}. Creating new gaze memory.")
            return {}
    return {}

def save_gaze_memory(file_path, data):
    try:
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=4)
    except Exception as e:
        print(f"Error saving gaze memory: {e}")

def clear_gaze_memory(file_path):
    try:
        with open(file_path, 'w') as f:
            json.dump({}, f)
        print(f"Cleared gaze memory in {file_path}")
    except Exception as e:
        print(f"Error clearing gaze memory: {e}")

def filter_outliers(history, threshold=2.0):
    #Αφαιρεί τα σημεία που απέχουν σημαντικά από τον μέσο όρο 

    if len(history) < 4:  # Χρειαζόμαστε αρκετά σημεία για στατιστική ανάλυση
        return history
    
    # Υπολογισμός μέσου όρου
    x_values = [p[0] for p in history]
    y_values = [p[1] for p in history]
    
    # Εφαρμογή διάμεσου (median) αντί για μέσο όρο για καλύτερη αντοχή σε ακραίες τιμές
    median_x = np.median(x_values)
    median_y = np.median(y_values)
    
    # Υπολογισμός τυπικής απόκλισης
    std_x = np.std(x_values)
    std_y = np.std(y_values)
    
    # Αν η τυπική απόκλιση είναι πολύ μικρή (σταθερό βλέμμα), βάλε μια ελάχιστη τιμή
    std_x = max(std_x, 5)  # pixels
    std_y = max(std_y, 5)  # pixels
    
    # Φιλτράρισμα των σημείων
    filtered_history = []
    for x, y in history:
        # Υπολογισμός απόστασης από τη διάμεσο σε μονάδες τυπικής απόκλισης
        z_x = abs(x - median_x) / std_x
        z_y = abs(y - median_y) / std_y
        
        # Αν και οι δύο διαστάσεις είναι εντός των ορίων, κράτησε το σημείο
        if z_x <= threshold and z_y <= threshold:
            filtered_history.append((x, y))
    
    # Αν φιλτράραμε όλα τα σημεία, επέστρεψε τουλάχιστον το σημείο που βρίσκεται πιο κοντά στη διάμεσο
    if not filtered_history and history:
        closest_point = min(history, key=lambda p: ((p[0]-median_x)**2 + (p[1]-median_y)**2)**0.5)
        filtered_history.append(closest_point)
        
    return filtered_history


def calculate_weighted_average(history, decay=0.85):
    """
    Υπολογίζει έναν σταθμισμένο μέσο όρο των σημείων εστίασης, δίνοντας μεγαλύτερο
    βάρος στα πιο πρόσφατα σημεία.
    
    Args:
        history: Λίστα σημείων (x, y)
        decay: Συντελεστής φθοράς. Υψηλότερη τιμή δίνει μεγαλύτερο βάρος στα πρόσφατα σημεία.
    
    Returns:
        tuple: (avg_x, avg_y) οι σταθμισμένοι μέσοι όροι
    """
    if not history:
        return None, None
    
    total_weight = 0
    weighted_x = 0
    weighted_y = 0
    
    # Τα σημεία στην ιστορία είναι με χρονολογική σειρά (παλαιότερα -> νεότερα)
    for i, (x, y) in enumerate(history):
        # Το βάρος αυξάνεται εκθετικά για τα πιο πρόσφατα σημεία
        weight = decay ** (len(history) - i - 1)
        weighted_x += x * weight
        weighted_y += y * weight
        total_weight += weight
    
    if total_weight > 0:
        avg_x = int(weighted_x / total_weight)
        avg_y = int(weighted_y / total_weight)
        return avg_x, avg_y
    else:
        return None, None

def detect_stable_gaze(history, max_distance=20, min_duration=0.3, min_points=4):
    """
    Ανιχνεύει αν το βλέμμα είναι σταθερό (χαμηλή διακύμανση στις θέσεις).
    Βελτιωμένη έκδοση με περισσότερα κριτήρια.
    
    Args:
        history: Λίστα σημείων (x, y, timestamp)
        max_distance: Μέγιστη επιτρεπτή απόκλιση για να θεωρηθεί σταθερό το βλέμμα
        min_duration: Ελάχιστη διάρκεια σταθερού βλέμματος σε δευτερόλεπτα
        min_points: Ελάχιστος αριθμός σημείων για αξιόπιστη ανίχνευση
        
    Returns:
        bool: True αν το βλέμμα είναι σταθερό, False διαφορετικά
    """
    if len(history) < min_points:
        return False
    
    # Διαχωρισμός των συντεταγμένων και timestamps
    points = [(p[0], p[1]) for p in history]
    timestamps = [p[2] for p in history] if len(history[0]) > 2 else None
    
    # Έλεγχος χρονικής διάρκειας αν υπάρχουν timestamps
    if timestamps and max(timestamps) - min(timestamps) < min_duration:
        return False
        
    # Υπολογισμός διάμεσου αντί για μέσο όρο (πιο ανθεκτικό σε ακραίες τιμές)
    x_values = [p[0] for p in points]
    y_values = [p[1] for p in points]
    
    median_x = np.median(x_values)
    median_y = np.median(y_values)
    
    # Υπολογισμός τυπικής απόκλισης
    std_x = np.std(x_values)
    std_y = np.std(y_values)
    
    # Μέγιστη απόσταση από τη διάμεσο
    max_dist_from_median = max(
        max(abs(x - median_x) for x in x_values),
        max(abs(y - median_y) for y in y_values)
    )
    
    # Ελέγχουμε επιπλέον και τον συντελεστή μεταβλητότητας 
    # (coefficient of variation = std / mean)
    cv_x = std_x / np.mean(x_values) if np.mean(x_values) != 0 else float('inf')
    cv_y = std_y / np.mean(y_values) if np.mean(y_values) != 0 else float('inf')
    
    # Είναι σταθερό αν:
    # 1. Οι τυπικές αποκλίσεις είναι μικρές
    # 2. Η μέγιστη απόσταση από τη διάμεσο είναι μικρή
    # 3. Οι συντελεστές μεταβλητότητας είναι μικροί (< 0.1 είναι σχετικά σταθερό)
    is_stable = (
        std_x < max_distance/2 and 
        std_y < max_distance/2 and 
        max_dist_from_median < max_distance and
        cv_x < 0.1 and
        cv_y < 0.1
    )
    
    return is_stable

def detect_window_transition(history, velocity_threshold=1000):
    """
    Ανιχνεύει αν το βλέμμα κινείται πολύ γρήγορα, υποδεικνύοντας μετάβαση παραθύρου ή saccade.
    
    Args:
        history: Λίστα σημείων (x, y, timestamp)
        velocity_threshold: Κατώφλι ταχύτητας (pixels/sec) πάνω από το οποίο θεωρείται μετάβαση
        
    Returns:
        bool: True αν ανιχνεύθηκε μετάβαση, False διαφορετικά
    """
    if len(history) < 2 or len(history[0]) < 3:
        return False
        
    # Υπολογισμός ταχύτητας μεταξύ διαδοχικών σημείων
    for i in range(1, len(history)):
        x1, y1, t1 = history[i-1]
        x2, y2, t2 = history[i]
        
        dt = t2 - t1
        if dt > 0:  # Αποφυγή διαίρεσης με το μηδέν
            dx = x2 - x1
            dy = y2 - y1
            distance = np.sqrt(dx*dx + dy*dy)
            velocity = distance / dt  # pixels/sec
            
            if velocity > velocity_threshold:
                return True
                
    return False

def is_in_ui_zone(x, y, screen_width, screen_height, exclude_zones=None):
    """
    Ελέγχει αν το βλέμμα του χρήστη βρίσκεται σε περιοχή που λογικά
    είναι για να αλλάξει παράθυρο.
    Πάνω μέρος ή κάτω μέρος
    """
    # Προεπιλεγμένες περιοχές UI (ως ποσοστό της οθόνης)
    top_ui_height = 130  # pixels για tabs/title bars
    bottom_ui_height = 95  # pixels για taskbar
    
    # Έλεγχος για την κορυφή (tabs, title bars)
    if y <= top_ui_height:
        return True
    
    # Έλεγχος για το κάτω μέρος (taskbar)
    if y >= screen_height - bottom_ui_height:
        return True
    
    # Προσθήκη custom zones αν υπάρχουν
    if exclude_zones:
        for zone in exclude_zones:
            if 'x1' in zone and 'y1' in zone and 'x2' in zone and 'y2' in zone:
                if zone['x1'] <= x <= zone['x2'] and zone['y1'] <= y <= zone['y2']:
                    return True
    
    return False


class EyeTrackingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Eye Tracking")
        self.root.geometry("300x150")
        self.root.resizable(False, False)

        #calibration offset correction
        self.calibration_offset_x = 0
        self.calibration_offset_y = 0
        self.calibration_ppi = 96

        # UI zone filtering settings
        self.enable_ui_filtering = True  # Ενεργοποίηση φιλτραρίσματος UI zones
        self.custom_exclude_zones = []  # Custom περιοχές να αγνοηθούν
        self.ui_zone_buffer = 10  # Extra pixels buffer γύρω από UI zones

        self.session_id = str(uuid.uuid4())[:8]  # Unique session ID
        self.excel_data = []  # Λίστα για αποθήκευση δεδομένων Excel
        self.data_saved = False  # Flag για να αποφύγουμε πολλαπλές αποθηκεύσεις
        self.excel_filename = f"eye_tracking_data.xlsx"

        self.current_visit_logged = {}  # Track if current visit is logged

        # Center the window
        window_width = 300
        window_height = 150
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        center_x = int(screen_width/2 - window_width/2)
        center_y = int(screen_height/2 - window_height/2)
        self.root.geometry(f'{window_width}x{window_height}+{center_x}+{center_y}')
        
        # Add some padding
        main_frame = ttk.Frame(root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title label
        title_label = ttk.Label(main_frame, text="Eye Tracking Control", font=("Arial", 14, "bold"))
        title_label.pack(pady=5)
        
        # Buttons
        self.btn_frame = ttk.Frame(main_frame)
        self.btn_frame.pack(pady=10, fill=tk.X)
        
        self.start_button = ttk.Button(self.btn_frame, text="Έναρξη", command=self.start_tracking)
        self.start_button.pack(side=tk.LEFT, padx=5, expand=True, fill=tk.X)
        
        self.stop_button = ttk.Button(self.btn_frame, text="Τερματισμός", command=self.stop_tracking, state=tk.DISABLED)
        self.stop_button.pack(side=tk.RIGHT, padx=5, expand=True, fill=tk.X)
        
        # Status label
        self.status_var = tk.StringVar(value="Έτοιμο")
        self.status_label = ttk.Label(main_frame, textvariable=self.status_var, font=("Arial", 10))
        self.status_label.pack(pady=5)
        
        # Eye tracking thread and control
        self.tracking_thread = None
        self.stop_event = threading.Event()
        
        # Settings
        self.camera_index = 0
        self.filter_method = "kalman"
        self.calibration_method = "9p"
        self.history_size = 30
        self.stability_threshold = 15  # Pixels - όριο για να θεωρηθεί το βλέμμα σταθερό
        self.window_transition_time = 0.7  # Χρόνος αγνόησης δεδομένων μετά από αλλαγή παραθύρου (seconds)
        self.velocity_threshold = 600  # Κατώφλι ταχύτητας για ανίχνευση μεταβάσεων (pixels/sec)
        
        # protocol for application closing
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # Clear gaze memory at startup
        self.gaze_memory_file = "gaze_memory.json"
        clear_gaze_memory(self.gaze_memory_file)


    def pixels_to_cm(self, pixels, ppi):
        """Μετατρέπει pixels σε εκατοστά"""
        inches = pixels / ppi
        cm = inches * 2.54
        return cm


    def get_screen_ppi(self):
        """
        Υπολογίζει τα pixels per inch (PPI) της οθόνης.
        Μπορεί να ρυθμιστεί χειροκίνητα αν γνωρίζεις τα specs της οθόνης σου.
        """
        try:
            import ctypes
            user32 = ctypes.windll.user32
            
            # Screen dimensions σε pixels
            screen_width_px = user32.GetSystemMetrics(0)
            screen_height_px = user32.GetSystemMetrics(1)
            
            # Προσπάθεια να πάρει το physical size από τα Windows
            hdc = user32.GetDC(0)
            screen_width_mm = ctypes.windll.gdi32.GetDeviceCaps(hdc, 4)  # HORZSIZE
            screen_height_mm = ctypes.windll.gdi32.GetDeviceCaps(hdc, 6)  # VERTSIZE
            user32.ReleaseDC(0, hdc)
            
            if screen_width_mm > 0 and screen_height_mm > 0:
                # Υπολογισμός PPI (pixels per inch)
                ppi_x = (screen_width_px / screen_width_mm) * 25.4
                ppi_y = (screen_height_px / screen_height_mm) * 25.4
                ppi = (ppi_x + ppi_y) / 2  # Μέσος όρος
                
                return ppi, screen_width_mm / 10, screen_height_mm / 10  # mm -> cm
            else:
                # Fallback: Τυπική τιμή για laptop/desktop (96 DPI στα Windows)
                # Μπορείς να το αλλάξεις με το δικό σου monitor specs
                return 96, None, None
                
        except Exception as e:
            print(f"[PPI Error] {e}, using default 96 PPI")
            return 96, None, None
        
    def show_calibration_validation(self, gaze_estimator, cap):
        """
        Δείχνει οπτικοποίηση της ακρίβειας του calibration
        Εμφανίζει τα σημεία-στόχους και τα σημεία που εντόπισε το σύστημα
        """
        root = tk.Tk()
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        root.destroy()

        # Υπολογισμός PPI για μετατροπή pixels -> cm
        ppi, screen_width_cm, screen_height_cm = self.get_screen_ppi()
        print(f"[Screen] PPI: {ppi:.1f}, Size: {screen_width_cm}x{screen_height_cm} cm" if screen_width_cm else f"[Screen] PPI: {ppi:.1f} (default)")
        
        # Validation points (same as calibration points)
        validation_points = [
            (screen_width * 0.1, screen_height * 0.1),   # Top-left
            (screen_width * 0.5, screen_height * 0.1),   # Top-center
            (screen_width * 0.9, screen_height * 0.1),   # Top-right
            (screen_width * 0.1, screen_height * 0.5),   # Middle-left
            (screen_width * 0.5, screen_height * 0.5),   # Center
            (screen_width * 0.9, screen_height * 0.5),   # Middle-right
            (screen_width * 0.1, screen_height * 0.9),   # Bottom-left
            (screen_width * 0.5, screen_height * 0.9),   # Bottom-center
            (screen_width * 0.9, screen_height * 0.9),   # Bottom-right
        ]
        
        detected_points = []
        
        # Validation window
        val_window = tk.Tk()  # Άλλαξε από Toplevel σε Tk
        val_window.attributes('-fullscreen', True)
        val_window.attributes('-topmost', True)
        val_window.configure(bg='black')
        val_window.focus_force()  # Πρόσθεσε focus
        
        canvas = tk.Canvas(val_window, width=screen_width, height=screen_height, 
                        bg='black', highlightthickness=0)
        canvas.pack()
        
        # Συλλογή δεδομένων για κάθε validation point
        for target_x, target_y in validation_points:
            # Μεγαλύτερη κύρια κουκίδα
            target_radius = 35  
            target_dot = canvas.create_oval(
                target_x - target_radius, target_y - target_radius,
                target_x + target_radius, target_y + target_radius,
                fill='green', outline='white', width=2
            )

            # Λευκή μικρή κουκίδα στο κέντρο
            center_radius = 5
            center_dot = canvas.create_oval(
                target_x - center_radius, target_y - center_radius,
                target_x + center_radius, target_y + center_radius,
                fill='white', outline='white'
            )

            val_window.update()
            time.sleep(0.5)  # μικρή καθυστέρηση πριν συλλέξεις gaze samples

            # Συλλογή gaze data όπως πριν
            gaze_samples = []
            start_time = time.time()
            while time.time() - start_time < 1.0:
                ret, frame = cap.read()
                if not ret:
                    continue

                features, blink_detected = gaze_estimator.extract_features(frame)
                if features is not None and not blink_detected:
                    X = np.array([features])
                    gaze_point = gaze_estimator.predict(X)[0]
                    gaze_samples.append((int(gaze_point[0]), int(gaze_point[1])))

                time.sleep(0.033)

            if gaze_samples:
                avg_x = int(np.mean([p[0] for p in gaze_samples]))
                avg_y = int(np.mean([p[1] for p in gaze_samples]))
                detected_points.append((avg_x, avg_y))
            else:
                detected_points.append(None)

            # Καθαρισμός κύριου και κεντρικού κύκλου πριν τον επόμενο στόχο
            canvas.delete(target_dot)
            canvas.delete(center_dot)

        
        # Εμφάνιση αποτελεσμάτων
        canvas.delete("all")


        # Υπολογισμός συνολικής ακρίβειας
        total_error = 0
        total_error_x = 0  # Νέο: Συνολική απόκλιση X
        total_error_y = 0  # Νέο: Συνολική απόκλιση Y
        valid_points = 0

        for i, (target_x, target_y) in enumerate(validation_points):
            # Target point (πράσινο)
            canvas.create_oval(
                target_x - 12, target_y - 12,
                target_x + 12, target_y + 12,
                fill='green', outline='white', width=2
            )
            canvas.create_text(
                target_x, target_y - 25,
                text="Target", fill='green', font=('Arial', 10, 'bold')
            )
            
            # Detected point (κόκκινο)
            if detected_points[i] is not None:
                detected_x, detected_y = detected_points[i]
                canvas.create_oval(
                    detected_x - 12, detected_y - 12,
                    detected_x + 12, detected_y + 12,
                    fill='red', outline='yellow', width=2
                )
                
                # Γραμμή σύνδεσης
                canvas.create_line(
                    target_x, target_y, detected_x, detected_y,
                    fill='cyan', width=2, dash=(5, 5)
                )
                
                # Υπολογισμός απόκλισης
                error_px = np.sqrt((target_x - detected_x)**2 + (target_y - detected_y)**2)
                error_cm = self.pixels_to_cm(error_px, ppi)
                
                # Υπολογισμός αποκλίσεων ανά άξονα (absolute για display)
                error_x_px = abs(target_x - detected_x)
                error_y_px = abs(target_y - detected_y)

                # Υπολογισμός signed offset για correction
                # Θετικό = το σύστημα βλέπει πιο δεξιά/κάτω από το target
                offset_x = detected_x - target_x
                offset_y = detected_y - target_y

                total_error += error_px
                total_error_x += error_x_px
                total_error_y += error_y_px
                valid_points += 1





                # Εμφάνιση απόκλισης σε cm ΚΑΙ pixels
                canvas.create_text(
                    (target_x + detected_x) / 2,
                    (target_y + detected_y) / 2 - 10,
                    text=f"{error_cm:.2f} cm\n({error_px:.0f}px)",
                    fill='yellow', font=('Arial', 9), justify='center'
                )


        # Μέση απόκλιση
        avg_error_px = total_error / valid_points if valid_points > 0 else 0
        avg_error_cm = self.pixels_to_cm(avg_error_px, ppi)

        # Νέο: Μέσες αποκλίσεις ανά άξονα
        avg_error_x_px = total_error_x / valid_points if valid_points > 0 else 0
        avg_error_y_px = total_error_y / valid_points if valid_points > 0 else 0
        avg_error_x_cm = self.pixels_to_cm(avg_error_x_px, ppi)
        avg_error_y_cm = self.pixels_to_cm(avg_error_y_px, ppi)

        # Υπολογισμός μέσου offset για διόρθωση
        offset_x_sum = 0
        offset_y_sum = 0
        for i, (target_x, target_y) in enumerate(validation_points):
            if detected_points[i] is not None:
                detected_x, detected_y = detected_points[i]
                offset_x_sum += (detected_x - target_x)
                offset_y_sum += (detected_y - target_y)

        if valid_points > 0:
            self.calibration_offset_x = offset_x_sum / valid_points
            self.calibration_offset_y = offset_y_sum / valid_points
            self.calibration_ppi = ppi
            
            # Μετατροπή σε cm για καλύτερη κατανόηση
            offset_x_cm = self.pixels_to_cm(abs(self.calibration_offset_x), ppi)
            offset_y_cm = self.pixels_to_cm(abs(self.calibration_offset_y), ppi)
            direction_x = "δεξιά" if self.calibration_offset_x > 0 else "αριστερά"
            direction_y = "κάτω" if self.calibration_offset_y > 0 else "πάνω"
            
            print(f"[Calibration Offset] X: {self.calibration_offset_x:.1f}px ({offset_x_cm:.2f}cm {direction_x}), Y: {self.calibration_offset_y:.1f}px ({offset_y_cm:.2f}cm {direction_y})")

        # Κείμενο αποτελεσμάτων
        result_text = f"Calibration Validation Results\n\n"
        result_text += f"Average Error: {avg_error_cm:.2f} cm ({avg_error_px:.1f} px)\n"
        result_text += f"X-axis Error: {avg_error_x_cm:.2f} cm ({avg_error_x_px:.1f} px)\n"  # Νέο
        result_text += f"Y-axis Error: {avg_error_y_cm:.2f} cm ({avg_error_y_px:.1f} px)\n"  # Νέο
        result_text += f"Valid Points: {valid_points}/{len(validation_points)}\n"      

        if screen_width_cm:
            result_text += f"Screen Size: {screen_width_cm:.1f} x {screen_height_cm:.1f} cm\n\n"
        else:
            result_text += f"(Using default PPI: {ppi})\n\n"

        # Αξιολόγηση βάσει cm
        if avg_error_cm < 3.0:  # 3cm
            result_text += "✓ Excellent calibration!"
            result_color = 'lightgreen'
        elif avg_error_cm < 5.0:  # 5cm
            result_text += "⚠ Good calibration"
            result_color = 'yellow'
        else:
            result_text += "✗ Poor calibration - Consider recalibrating"
            result_color = 'orange'

        result_text += f"\n(Webcam tracking: ~{avg_error_cm:.1f}cm error is normal)"



        canvas.create_rectangle(
            screen_width/2 - 250, 30,
            screen_width/2 + 250, 150,
            fill='black', outline='white', width=2
        )
        canvas.create_text(
            screen_width/2, 90,
            text=result_text,
            fill=result_color,
            font=('Arial', 14, 'bold'),
            justify='center'
        )
        
        # Legend
        legend_y = screen_height - 100
        canvas.create_oval(50, legend_y, 70, legend_y + 20, fill='green', outline='white')
        canvas.create_text(150, legend_y + 10, text="Target Point", fill='white', anchor='w')
        
        canvas.create_oval(50, legend_y + 30, 70, legend_y + 50, fill='red', outline='yellow')
        canvas.create_text(150, legend_y + 40, text="Detected Point", fill='white', anchor='w')
        
        canvas.create_text(
            screen_width/2, screen_height - 30,
            text="Press SPACE to continue or R to recalibrate",
            fill='white', font=('Arial', 12)
        )
        
        val_window.update()
        
        # Αναμονή για user input
        recalibrate = [False]
        continue_pressed = [False]  # Πρόσθεσε αυτό

        def on_key(event):
            if event.keysym == 'space':
                continue_pressed[0] = True  # Άλλαξε
                val_window.quit()  # Άλλαξε από destroy σε quit
            elif event.keysym == 'r' or event.keysym == 'R':
                recalibrate[0] = True
                val_window.quit()  # Άλλαξε από destroy σε quit

        val_window.bind('<Key>', on_key)
        val_window.mainloop()

        val_window.destroy()  # Πρόσθεσε destroy μετά το mainloop
        
        return recalibrate[0]
    

    def start_tracking(self):
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.status_var.set("Εκκίνηση...")
        self.data_saved = False  # Reset το flag για το νέο session

        # Κρύψιμο του κύριου παραθύρου για unobstructed calibration
        self.root.withdraw()
        
        # καθάριση μνήμης
        self.stop_event.clear()
        
        # Start tracking in a separate thread
        self.tracking_thread = threading.Thread(target=self.run_eye_tracking)
        self.tracking_thread.daemon = True
        self.tracking_thread.start()
    
    def stop_tracking(self):
        if self.tracking_thread and self.tracking_thread.is_alive():
            self.status_var.set("Τερματισμός...")
            self.stop_event.set()
            self.tracking_thread.join(2.0)  # Wait up to 2 seconds for clean shutdown
            
            # Clear the gaze memory file
            clear_gaze_memory(self.gaze_memory_file)
            if not self.data_saved:
                self.save_excel_data()
        
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.status_var.set("Έτοιμο")
    
    def on_closing(self):
        self.stop_tracking()  # This will also clear the JSON file
        self.root.destroy()

    def log_to_excel(self, window_name, x, y, raw_x, raw_y, visit_number):
        excel_file = os.path.join(os.path.dirname(__file__), "gaze_log.xlsx")

        if not os.path.exists(excel_file):
            wb = Workbook()
            ws = wb.active
            ws.title = "Gaze Data"
            ws.append(["Session ID", "Παράθυρο", "Επίσκεψη", "X", "Y", "rawX", "rawY", "Ημερομηνία & Ώρα"])
            wb.save(excel_file)

        wb = openpyxl.load_workbook(excel_file)
        ws = wb.active

        # Προσθήκη πάντα νέας γραμμής για κάθε επίσκεψη
        ws.append([
            self.session_id,
            window_name,
            visit_number,
            x if x is not None else "",
            y if y is not None else "",
            raw_x if raw_x is not None else "",
            raw_y if raw_y is not None else "",
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ])

        wb.save(excel_file)



    def update_kalman_parameters(self, kalman, stability_detected):
        """Προσαρμόζει δυναμικά τις παραμέτρους του φίλτρου Kalman"""
        if stability_detected:
            # Χαμηλότερος θόρυβος διαδικασίας για πιο σταθερή πρόβλεψη
            kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.5
            kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5
        else:
            # Υψηλότερος θόρυβος διαδικασίας για πιο γρήγορη προσαρμογή σε μεταβολές
            kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 10
            kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2
        return kalman
    
    def find_best_focus_point(self, window_data):
        """
        Βρίσκει το καλύτερο σημείο εστίασης αναλύοντας τα καταγεγραμμένα δεδομένα βλέμματος.
        Δίνει έμφαση στα σημεία σταθερού βλέμματος και αγνοεί τις μεταβάσεις.
        """
        if not window_data or not isinstance(window_data, dict) or "history" not in window_data or not window_data["history"]:
            return None, None
        
        # Λήψη ιστορικού σημείων
        history = window_data["history"]
        if not history:
            return None, None
    
        # Φιλτράρισμα ακραίων τιμών (αυτές που προκύπτουν από μεταβάσεις)
        filtered_history = filter_outliers(history, threshold=0.8)  # Μειώνουμε το threshold για πιο αυστηρό φιλτράρισμα
        if not filtered_history:
            # Αν όλα τα σημεία φιλτραρίστηκαν, χρησιμοποιούμε τουλάχιστον τα μεσαία σημεία
            # που πιθανότατα αντιπροσωπεύουν το σταθερό βλέμμα και όχι τη μετάβαση
            if len(history) > 4:
                quarter = len(history) // 4
                filtered_history = history[quarter:-quarter]  # Αγνοούμε το πρώτο και τελευταίο τέταρτο
            else:
                filtered_history = history
            
        # Αναγνώριση ομάδων (clusters) σταθερού βλέμματος
        stable_clusters = self.identify_stable_clusters(filtered_history, max_distance=12)
        
        if stable_clusters:
            # Εάν βρέθηκαν συστάδες σταθερού βλέμματος, χρησιμοποίησε τη μεγαλύτερη
            largest_cluster = max(stable_clusters, key=len)
            if len(largest_cluster) >= 3:  # Τουλάχιστον 3 σημεία για αξιόπιστο μέσο όρο
                x_values = [p[0] for p in largest_cluster]
                y_values = [p[1] for p in largest_cluster]
                avg_x = int(np.mean(x_values))
                avg_y = int(np.mean(y_values))
                print(f"Εντοπίστηκε σταθερή συστάδα βλέμματος: ({avg_x}, {avg_y}) με {len(largest_cluster)} σημεία")
                return avg_x, avg_y
        
        # Αν δεν βρέθηκαν συστάδες, χρησιμοποίησε σταθμισμένο μέσο όρο
        # αλλά δίνοντας μικρότερο βάρος στα άκρα που μπορεί να είναι μεταβάσεις
        if len(filtered_history) > 2:
            # Αγνοούμε τα σημεία αρχής και τέλους που είναι πιθανό να είναι μεταβάσεις
            adjusted_history = filtered_history[1:-1] if len(filtered_history) > 3 else filtered_history
            avg_x, avg_y = calculate_weighted_average(adjusted_history, decay=0.85)  # Μειωμένο decay για πιο ισορροπημένη στάθμιση
            return avg_x, avg_y
        
        # Fallback: απλός μέσος όρος αν έχουμε λίγα σημεία
        if filtered_history:
            x_values = [p[0] for p in filtered_history]
            y_values = [p[1] for p in filtered_history]
            avg_x = int(np.mean(x_values))
            avg_y = int(np.mean(y_values))
            return avg_x, avg_y
    
        return None, None

    
    def identify_stable_clusters(self, history, max_distance=10, min_points=8):
        """
        βοηθητική συνάρτηση της find_best_focus_point
        Εντοπίζει ομάδες σημείων που αντιπροσωπεύουν σταθερό βλέμμα.
        χρησιμοποιεί DBSCAN για εύρεση συστάδων.
        """
        if len(history) < min_points:
            return []
        
        try:
            # Χρήση DBSCAN για αποτελεσματικότερη εύρεση συστάδων
            from sklearn.cluster import DBSCAN
            import numpy as np
            
            # Μετατροπή σε numpy array για το DBSCAN
            points = np.array(history)
            
            # Εφαρμογή DBSCAN
            db = DBSCAN(eps=max_distance, min_samples=min_points).fit(points)
            labels = db.labels_
            
            # Δημιουργία συστάδων από τις ετικέτες
            clusters = []
            unique_labels = set(labels)
            
            for label in unique_labels:
                # -1 είναι για τα σημεία που θεωρούνται θόρυβος (δεν ανήκουν σε κάποια συστάδα)
                if label != -1:
                    cluster_points = [history[i] for i in range(len(history)) if labels[i] == label]
                    if len(cluster_points) >= min_points:
                        clusters.append(cluster_points)
            
            return clusters
            
        except ImportError:
            # Fallback αν δεν υπάρχει η sklearn - χρησιμοποιούμε απλούστερο αλγόριθμο
            clusters = []
            visited = [False] * len(history)
            
            for i in range(len(history)):
                if visited[i]:
                    continue
                    
                # Δημιουργία νέας συστάδας ξεκινώντας από το τρέχον σημείο
                cluster = [history[i]]
                visited[i] = True
                
                # Εύρεση γειτονικών σημείων
                for j in range(len(history)):
                    if not visited[j]:
                        x1, y1 = history[i]
                        x2, y2 = history[j]
                        distance = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                        
                        if distance <= max_distance:
                            cluster.append(history[j])
                            visited[j] = True
                
                # Προσθήκη της συστάδας αν έχει αρκετά σημεία
                if len(cluster) >= min_points:
                    clusters.append(cluster)
            
        return clusters
    
    def save_excel_data(self):
        """Αποθηκεύει τα δεδομένα σε Excel αρχείο διατηρώντας τα προηγούμενα sessions"""
        if not self.excel_data:
            return
            
        try:
            # Έλεγχος αν υπάρχει ήδη το αρχείο
            if os.path.exists(self.excel_filename):
                # Διάβασμα υπαρχόντων δεδομένων
                existing_df = pd.read_excel(self.excel_filename)
                
                # Δημιουργία DataFrame με τα νέα δεδομένα
                new_df = pd.DataFrame(self.excel_data)
                
                # Συνδυασμός παλιών και νέων δεδομένων
                combined_df = pd.concat([existing_df, new_df], ignore_index=True)
                
                # Ταξινόμηση κατά timestamp
                combined_df = combined_df.sort_values('timestamp', ascending=True)
                
                # Αποθήκευση
                combined_df.to_excel(self.excel_filename, index=False)
                print(f"[Excel] Ενημερώθηκε: {self.excel_filename} (Σύνολο: {len(combined_df)} records)")
            else:
                # Δημιουργία νέου αρχείου
                df = pd.DataFrame(self.excel_data)
                df.to_excel(self.excel_filename, index=False)
                print(f"[Excel] Νέο αρχείο: {self.excel_filename} ({len(self.excel_data)} records)")
                
        except Exception as e:
            print(f"[Excel Error] {e}")

    def apply_calibration_correction(self, x, y):
        if x is None or y is None:
            return None, None

        corrected_x = int(x - self.calibration_offset_x)
        corrected_y = int(y - self.calibration_offset_y)

        return corrected_x, corrected_y


    def log_focus_point(self, raw_x, raw_y, corrected_x, corrected_y, window_name):
        """Καταγράφει το σημείο εστίασης στα δεδομένα Excel"""
        data_entry = {
            'timestamp': datetime.now().isoformat(),
            'session_id': self.session_id,
            'window_name': window_name,
            'focus_x': corrected_x,
            'focus_y': corrected_y,
            'rawX' : raw_x,
            'rawY' : raw_y
        }
        self.excel_data.append(data_entry)
        print(f"[Excel Log] Καταγραφή: {window_name} -> ({corrected_x}, {corrected_y})")

    def run_eye_tracking(self):
        try:
            gaze_estimator = GazeEstimator()
            
            # Initialize calibration
            self.status_var.set("Εκτέλεση calibration...")
            self.root.update()

            if self.calibration_method == "9p":
                run_9_point_calibration(gaze_estimator, camera_index=self.camera_index)
            elif self.calibration_method == "5p":
                run_5_point_calibration(gaze_estimator, camera_index=self.camera_index)
            else:
                run_lissajous_calibration(gaze_estimator, camera_index=self.camera_index)

            # Validation visualization
            self.status_var.set("Validation...")
            self.root.update()
            
            cap_temp = cv2.VideoCapture(self.camera_index)
            needs_recalibration = self.show_calibration_validation(gaze_estimator, cap_temp)
            cap_temp.release()
            
            if needs_recalibration:
                self.status_var.set("Επανάληψη calibration...")
                self.root.update()
                time.sleep(1)

            # Επαναφορά του κύριου παραθύρου μετά το calibration
            self.root.after(0, lambda: self.root.deiconify())

            # Get screen dimensions for overlay
            root = tk.Tk()
            screen_width = root.winfo_screenwidth()
            screen_height = root.winfo_screenheight()
            root.destroy()

            overlay = TransparentDotOverlay(screen_width, screen_height)

            cap = cv2.VideoCapture(self.camera_index)

            # Initialize filter
            if self.filter_method == "kalman":
                kalman = cv2.KalmanFilter(4, 2)
                kalman.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
                kalman.transitionMatrix = np.array(
                    [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
                )
                kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 10
                kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1
                kalman.statePre = np.zeros((4, 1), np.float32)
                kalman.statePost = np.zeros((4, 1), np.float32)

            if self.filter_method == "kde":
                gaze_history = []
                time_window = 0.5  # seconds

            last_window = None
            window_focus_map = load_gaze_memory(self.gaze_memory_file)
            
            # Κρατάμε ιστορικό των ήδη visited παραθύρων
            visited_windows = set(window_focus_map.keys())
            
            # Εισαγωγή δομών για την παρακολούθηση μεταβάσεων παραθύρων
            last_window_change_time = time.time()
            is_in_transition = True  # Αρχικά θεωρούμε ότι είμαστε σε μετάβαση
            transition_cooldown = 0.5  # Χρόνος αναμονής μετά από μετάβαση παραθύρου
            
            # Λεξικό για αποθήκευση σημείων με timestamps για κάθε παράθυρο
            window_gaze_points = {}
            
            # Μετρητής σταθερότητας για κάθε παράθυρο
            window_stability_count = {}
            
            self.status_var.set("Παρακολούθηση...")
            self.root.update()

            while not self.stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    continue

                current_time = time.time()
                features, blink_detected = gaze_estimator.extract_features(frame)
                x_pred = y_pred = None

                if features is not None and not blink_detected:
                    X = np.array([features])
                    gaze_point = gaze_estimator.predict(X)[0]
                    x, y = int(gaze_point[0]), int(gaze_point[1])

                    if self.filter_method == "kalman":
                        prediction = kalman.predict()
                        x_pred = int(prediction[0][0])
                        y_pred = int(prediction[1][0])
                        x_pred = max(0, min(x_pred, screen_width - 1))
                        y_pred = max(0, min(y_pred, screen_height - 1))
                        measurement = np.array([[np.float32(x)], [np.float32(y)]])
                        if np.count_nonzero(kalman.statePre) == 0:
                            kalman.statePre[:2] = measurement
                            kalman.statePost[:2] = measurement
                        kalman.correct(measurement)

                    elif self.filter_method == "kde":
                        current_time = time.time()
                        gaze_history.append((current_time, x, y))
                        gaze_history = [
                            (t, gx, gy) for (t, gx, gy) in gaze_history if current_time - t <= time_window
                        ]
                        if len(gaze_history) > 1:
                            gaze_array = np.array([(gx, gy) for (t, gx, gy) in gaze_history])
                            try:
                                kde = gaussian_kde(gaze_array.T)
                                x_pred = int(np.mean(gaze_array[:, 0]))
                                y_pred = int(np.mean(gaze_array[:, 1]))
                            except np.linalg.LinAlgError:
                                x_pred, y_pred = x, y
                        else:
                            x_pred, y_pred = x, y
                    else:
                        x_pred, y_pred = x, y

                if x_pred is not None and y_pred is not None:
                    # Εφαρμογή calibration correction στο live tracking
                    x_corrected, y_corrected = self.apply_calibration_correction(x_pred, y_pred)
                    if x_corrected is not None and y_corrected is not None:
                        # Clamp στα όρια της οθόνης
                        x_corrected = max(0, min(x_corrected, screen_width - 1))
                        y_corrected = max(0, min(y_corrected, screen_height - 1))
                        overlay.update_dot(x_corrected, y_corrected)

                current_window = get_active_window_title()
                if current_window:
                    # Ελέγχουμε αν άλλαξε το παράθυρο
                    window_switched = current_window != last_window
                    
                    if window_switched:
                        print(f"[Switch] Από '{last_window}' -> '{current_window}'")
                        last_window_change_time = current_time
                        is_in_transition = True
                        
                        # --- SAVE FOCUS POINT FOR PREVIOUS WINDOW ---
                        if last_window and last_window in window_gaze_points:
                            if len(window_gaze_points[last_window]) > 3:
                                history_dict = {"history": [(x, y) for x, y, _ in window_gaze_points[last_window]]}
                                rawX, rawY = self.find_best_focus_point(history_dict)
                                focus_x, focus_y = self.apply_calibration_correction(rawX, rawY)
                                

                                if focus_x is not None and focus_y is not None:
                                    # Ensure window entry exists
                                    if last_window not in window_focus_map:
                                        window_focus_map[last_window] = {"history": [], "visits": 0}
                                    
                                    # Save focus point
                                    window_focus_map[last_window]["focus"] = (focus_x, focus_y)
                                    window_focus_map[last_window]["average_focus"] = {"x": focus_x, "y": focus_y}
                                    window_focus_map[last_window]["focus_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                    
                                    print(f"[Focus] Σημείο εστίασης για '{last_window}': ({focus_x}, {focus_y})")
                                    
                                    # LOG TO EXCEL - Only once per visit
                                    visits = window_focus_map[last_window].get("visits", 0)
                                    self.log_to_excel(last_window, focus_x, focus_y, rawX , rawY, visits)
                                    
                                    save_gaze_memory(self.gaze_memory_file, window_focus_map)
                        
                        # --- PREPARE NEW WINDOW ---
                        if current_window not in window_focus_map:
                            window_focus_map[current_window] = {"history": [], "visits": 0, "last_visit_time": None}
                        
                        # INCREMENT VISITS - Only once per switch
                        window_focus_map[current_window]["visits"] += 1
                        window_focus_map[current_window]["last_visit_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        
                        save_gaze_memory(self.gaze_memory_file, window_focus_map)
                        
                        # Initialize structures
                        if current_window not in window_gaze_points:
                            window_gaze_points[current_window] = []
                        if current_window not in window_stability_count:
                            window_stability_count[current_window] = 0
                        
                        # Blink previous focus point if exists
                        if current_window in visited_windows and "average_focus" in window_focus_map[current_window]:
                            focus = window_focus_map[current_window]["average_focus"]
                            if isinstance(focus, dict) and "x" in focus and "y" in focus:
                                print(f"[Επιστροφή] Αναβοσβήσιμο στο ({focus['x']}, {focus['y']})")
                                overlay.blink_dot(focus["x"], focus["y"])
                            elif isinstance(focus, tuple) and len(focus) == 2:
                                print(f"[Επιστροφή] Αναβοσβήσιμο στο ({focus[0]}, {focus[1]})")
                                overlay.blink_dot(focus[0], focus[1])
                        
                        visited_windows.add(current_window)
                        last_window = current_window
                    
                    # Έλεγχος αν είμαστε σε περίοδο μετάβασης
                    if is_in_transition and current_time - last_window_change_time >= transition_cooldown:
                        is_in_transition = False
                        print(f"[Transition] Τέλος περιόδου μετάβασης για '{current_window}'")
                        
                        # Καθαρισμός των δεδομένων που συλλέχθηκαν κατά τη μετάβαση
                        if current_window in window_gaze_points:
                            window_gaze_points[current_window] = []
                    
                    # Προσθήκη του τρέχοντος σημείου στο ιστορικό μόνο αν δεν είμαστε σε μετάβαση
                    if not is_in_transition and x_pred is not None and y_pred is not None:
                        # Έλεγχος αν το σημείο βρίσκεται σε UI zone που πρέπει να αγνοηθεί
                        if self.enable_ui_filtering and is_in_ui_zone(x_pred, y_pred, screen_width, screen_height, self.custom_exclude_zones):
                            print(f"[UI Filter] Αγνοήθηκε σημείο στη UI zone: ({x_pred}, {y_pred})")
                            continue  # Παράλειψη αποθήκευσης αυτού του σημείου
                        
                        # Προσθήκη του σημείου με timestamp
                        point_with_time = (x_pred, y_pred, current_time)
                        
                        # Αρχικοποίηση αν χρειάζεται
                        if current_window not in window_gaze_points:
                            window_gaze_points[current_window] = []
                        
                        window_gaze_points[current_window].append(point_with_time)
                        
                        # Κρατάμε ένα περιορισμένο αριθμό σημείων
                        max_points = 50  # Μεγαλύτερος αριθμός για καλύτερη ανάλυση
                        if len(window_gaze_points[current_window]) > max_points:
                            window_gaze_points[current_window] = window_gaze_points[current_window][-max_points:]
                        
                        # Έλεγχος για σταθερό βλέμμα
                        recent_points = window_gaze_points[current_window][-min(10, len(window_gaze_points[current_window])):]
                        is_stable = detect_stable_gaze(recent_points, max_distance=15)
                        
                        if is_stable:
                            window_stability_count[current_window] = window_stability_count.get(current_window, 0) + 1
                            
                            # Μετά από αρκετές περιόδους σταθερότητας, υπολογίζουμε το σημείο εστίασης

                if cv2.waitKey(1) == 27 or self.stop_event.is_set():
                    break
                time.sleep(0.018)

    # Καθαρισμός πριν τον τερματισμό κ υπολογισμός τελικών σημείων εστίασης για όλα τα παράθυρα
            for window_name, points in window_gaze_points.items():
                if len(points) > 3:
                    # Μετατροπή σε απλό λεξικό για το find_best_focus_point
                    history_dict = {"history": [(x, y) for x, y, _ in points]}
                    rawX, rawY = self.find_best_focus_point(history_dict)
                    focus_x, focus_y = self.apply_calibration_correction(rawX, rawY)  
                    
                # Cleanup
                cap.release()
                overlay.close()
                save_gaze_memory(self.gaze_memory_file, window_focus_map)
                print("Eye tracking terminated cleanly.")
            self.save_excel_data()
        finally:
            return;



def main():
    root = tk.Tk()
    app = EyeTrackingApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
  
