import serial
import time
import numpy as np
import pickle

# ---------------- 1. LOAD MODEL ----------------
print("Loading Machine Learning model...")
try:
    with open('audio_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("Model loaded successfully!")
except FileNotFoundError:
    print("ERROR: 'audio_model.pkl' not found. Make sure it is in the same folder as this script.")
    exit()

# ---------------- 2. SERIAL SETUP ----------------
# Change 'COM3' to match your ESP32's port
ESP32_PORT = 'COM3' 
BAUD_RATE = 115200

print(f"Connecting to ESP32 on {ESP32_PORT}...")
ser = serial.Serial(ESP32_PORT, BAUD_RATE, timeout=1)
time.sleep(2) # Allow ESP32 to reset upon connection

# ---------------- 3. CLASSIFICATION ----------------
def classify_audio(fft_array):
    # scikit-learn expects a 2D array (samples, features). 
    # We have 1 sample with 32 features, so we reshape it to (1, 32)
    features = fft_array.reshape(1, -1)
    
    # model.predict returns a list of predictions. We extract the first one.
    prediction = model.predict(features)[0]
    
    return prediction

# ---------------- 4. MAIN LOOP ----------------
print("Listening for live audio streams from ESP32...\n")

try:
    while True:
        if ser.in_waiting > 0:
            # Read and decode the serial line
            line = ser.readline().decode('utf-8').strip()
            
            # Check for the data marker
            if line.startswith("FFT:"):
                data_str = line.replace("FFT:", "")
                
                try:
                    # Convert string to float array
                    fft_values = np.array([float(x) for x in data_str.split(",")])
                    
                    # Ensure we received exactly 32 bins before trying to predict
                    if len(fft_values) == 32:
                        
                        # Feed the live data into the ML model
                        prediction = classify_audio(fft_values)
                        
                        # Send the single character command back to the ESP32
                        ser.write(prediction.encode('utf-8'))
                        
                        print(f"Predicted: [{prediction}] | Bins Processed: {len(fft_values)}")
                    else:
                        print(f"Warning: Corrupted data. Expected 32 bins, got {len(fft_values)}")
                        
                except ValueError:
                    # Catch errors if the Serial stream drops bits and sends garbled text
                    pass

except KeyboardInterrupt:
    print("\nClosing Serial connection.")
    ser.close()
