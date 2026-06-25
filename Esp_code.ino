#include <WiFi.h>//header file
#include "ThingSpeak.h"
#include <driver/i2s.h>
#include <arduinoFFT.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>

// ---------------- WIFI ----------------
char ssid[] = "12345678";
char pass[] = "123456789";

// ---------------- LCD ----------------
LiquidCrystal_I2C lcd(0x27, 16, 2);

// ---------------- OUTPUT ----------------
#define GREEN_LED 2
#define RED_LED 15
#define BUZZER 4

// ---------------- I2S MIC ----------------
#define I2S_WS 25
#define I2S_SD 33
#define I2S_SCK 26

#define SAMPLE_RATE 16000
#define BUFFER_SIZE 1024

double vReal[BUFFER_SIZE];
double vImag[BUFFER_SIZE];

ArduinoFFT<double> FFT(vReal, vImag, BUFFER_SIZE, SAMPLE_RATE);

unsigned long lastUpdate = 0;

// -------- CLASSIFICATION microphone --------
int classify(float freq, float amp)
{
  if (amp < 0.02) return 0; // Silence

  if (freq < 2000) return 1; // Noise

  if (freq >= 2000 && freq < 5000) return 2; // Low

  if (freq >= 5000 && freq < 8000) return 3; // Medium

  if (freq >= 8000) return 4; // High

  return 1;
}

// -------- I2S SETUP for microphone--------
void setupI2S() {

  i2s_config_t config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_I2S,
    .dma_buf_count = 8,
    .dma_buf_len = 64
  };

  i2s_pin_config_t pins = {
    .bck_io_num = I2S_SCK,
    .ws_io_num = I2S_WS,
    .data_out_num = -1,
    .data_in_num = I2S_SD
  };

  i2s_driver_install(I2S_NUM_0, &config, 0, NULL);
  i2s_set_pin(I2S_NUM_0, &pins);
}

// -------- GET FREQUENCY --------
float getFrequency(float &amp) {

  int32_t buffer[BUFFER_SIZE];
  size_t bytesRead;

  i2s_read(I2S_NUM_0, buffer, sizeof(buffer), &bytesRead, portMAX_DELAY);

  double sum = 0;

  for (int i = 0; i < BUFFER_SIZE; i++) {
    vReal[i] = (double)buffer[i] / 2147483648.0;
    vImag[i] = 0;
    sum += abs(vReal[i]);
  }

  amp = sum / BUFFER_SIZE;

  FFT.windowing(FFT_WIN_TYP_HAMMING, FFT_FORWARD);
  FFT.compute(FFT_FORWARD);
  FFT.complexToMagnitude();

  double peak = 0;
  int index = 0;

  for (int i = 1; i < BUFFER_SIZE / 2; i++) {
    if (vReal[i] > peak) {
      peak = vReal[i];
      index = i;
    }
  }

  return (index * SAMPLE_RATE) / BUFFER_SIZE;
}

// -------- SETUP for serial monitor --------
void setup() {

  Serial.begin(115200);

  pinMode(GREEN_LED, OUTPUT);
  pinMode(RED_LED, OUTPUT);
  pinMode(BUZZER, OUTPUT);

  lcd.init();
  lcd.backlight();

  lcd.setCursor(0,0);
  lcd.print("System Starting");

  WiFi.begin(ssid, pass);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    lcd.setCursor(0,1);
    lcd.print("Connecting...");
  }

  lcd.clear();
  lcd.print("WiFi Connected");

  setupI2S();
}
// -------- LOOP --------
void loop() {
  float amp = 0;
  // getFrequency updates the vReal array with FFT data
  float peakFreq = getFrequency(amp); 

  // 1. SEND DATA TO PYTHON
  // Instead of sending 512 values, we send 32 condensed bins to keep Serial fast
  int binsToProcess = 512;
  int binsToGroup = binsToProcess / 32; 
  
  Serial.print("FFT:"); // Start marker for Python
  for (int i = 0; i < 32; i++) {
    double sumBin = 0;
    for (int j = 0; j < binsToGroup; j++) {
      sumBin += vReal[(i * binsToGroup) + j];
    }
    Serial.print(sumBin);
    if (i < 31) Serial.print(",");
  }
  Serial.println(); // End the line

  // 2. LISTEN FOR PYTHON'S COMMAND
  if (Serial.available() > 0) {
    char command = Serial.read();

    // Clear previous hardware states
    digitalWrite(GREEN_LED, LOW);
    digitalWrite(RED_LED, LOW);
    noTone(BUZZER);
    lcd.clear();
    lcd.setCursor(0, 0);

    // 3. ACTIVATE HARDWARE BASED ON PYTHON
    if (command == 'S') {
      digitalWrite(GREEN_LED, HIGH);
      lcd.print("STATUS: SAFE");
      lcd.setCursor(0, 1);
      lcd.print("Normal Backgrnd");
    } 
    else if (command == 'H') {
      digitalWrite(GREEN_LED, HIGH); // Or use a Yellow LED if you add one
      lcd.print("STATUS: HUMAN");
      lcd.setCursor(0, 1);
      lcd.print("Speech/Activity");
    } 
    else if (command == 'L') {
      digitalWrite(RED_LED, HIGH);
      tone(BUZZER, 2500); // Trigger alarm
      lcd.print("WARNING: LEAK!");
      lcd.setCursor(0, 1);
      lcd.print("High Freq Gas");
    }
  }

  // Small delay to stabilize Serial stream
  delay(100); 
}
