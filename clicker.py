import pyautogui
import time

print("Keeping screen awake. Press Ctrl+C to stop.")

try:
    while True:
        x, y = pyautogui.position()
        pyautogui.moveTo(x + 1, y)
        pyautogui.moveTo(x, y)
        time.sleep(60)  # seconds
except KeyboardInterrupt:
    print("Stopped.")
