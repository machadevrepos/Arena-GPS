//in the code the q and r parameters are tuned where X (Forward). 
// using pcb for testing.
//integrated the buzzer and LED for status check 
// this code has a circular geofencing.
// MODIFIED FOR TILT COMPENSATION AND IMPROVED IMU HANDLING

#include <TinyGPSPlus.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <BasicLinearAlgebra.h>  // EKF Matrix library
#include <FastLED.h>
#include <Arduino.h>  // For PI, radians, etc.

// =========================================================================
// USER_CONFIGURATIONS - VERY IMPORTANT!
// =========================================================================
// Define how your MPU6050 axes are oriented relative to your device's movement.
// Example: If MPU's X-axis points forward on your device, READ_ACCEL_X uses a.acceleration.x.
// If it points backward, use -a.acceleration.x. If Y points forward, use a.acceleration.y, etc.
// This assumes a standard MPU6050 breakout.
//
// ax_body: Should be acceleration in the device's FORWARD direction.
// ay_body: Should be acceleration in the device's LEFTWARD direction (for standard EKF rotation).
// az_body: Should be acceleration in the device's UPWARD direction.
//
// gx_body_rads: Gyro rate around device's FORWARD axis (Roll: positive = right side down).
// gy_body_rads: Gyro rate around device's LEFTWARD axis (Pitch: positive = nose up).
// gz_body_rads: Gyro rate around device's UPWARD axis (Yaw: positive = turning right/clockwise).

#define GET_RAW_ACCEL_X() (a.acceleration.x)
#define GET_RAW_ACCEL_Y() (a.acceleration.y)
#define GET_RAW_ACCEL_Z() (a.acceleration.z)  // Should read approx +GRAVITY_MSS when Z-axis is up and still

#define GET_RAW_GYRO_X_RADS() (g.gyro.x)  // Roll rate
#define GET_RAW_GYRO_Y_RADS() (g.gyro.y)  // Pitch rate
#define GET_RAW_GYRO_Z_RADS() (g.gyro.z)  // Yaw rate
// --- End of USER_CONFIGURATIONS ---


// WS2812B
#define LED_PIN 15
#define NUM_LEDS 1
#define BRIGHTNESS 100
#define LED_TYPE WS2812B
#define COLOR_ORDER GRB
CRGB leds[NUM_LEDS];
// --- GPS Settings ---
#define RXD2 16
#define TXD2 17
#define GPS_BAUD 9600
TinyGPSPlus gps;
HardwareSerial gpsSerial(2);

// Parameter for the boundary
const float maxDistance = 5;  // Radius in meters
// Center point of the boundary - Use provided values
const double initialLatitude =33.574078;
const double initialLongitude = 73.020822;
double boundary_center_north = 0.0;
double boundary_center_east = 0.0;
bool boundary_center_calculated = false;

//Buzzer
const int buzzer = 14;
// --- MPU6050 Settings ---
Adafruit_MPU6050 mpu;
sensors_event_t a, g, temp;
const int MPU_CALIBRATION_SAMPLES = 1000;
const float GRAVITY_MSS = 9.80665f;

// --- Calibration Offsets ---
float accel_x_offset = 0.0f;
float accel_y_offset = 0.0f;
float accel_z_offset = 0.0f;  // This will make calibrated Z read GRAVITY_MSS when flat and Z-up
float gyro_x_offset = 0.0f;   // rad/s
float gyro_y_offset = 0.0f;   // rad/s
float gyro_z_offset = 0.0f;   // rad/s

// --- Tilt Estimation (Roll & Pitch) ---
float current_roll_rad = 0.0f;
float current_pitch_rad = 0.0f;
const float GYRO_ALPHA_TILT = 0.98f;  // Complementary filter coefficient for tilt (gyro dominant)

// --- Timing ---
unsigned long last_imu_read_time = 0;
unsigned long current_time_micros = 0;
float dt = 0.0f;

// ... other global variables ...
bool has_raw_gps_data = false;
bool ekf_updated_by_gps_this_cycle = false;  // <<< NEW GLOBAL VARIABLE
// --- EKF Variables ---
using namespace BLA;
Matrix<5, 1> x = { 0, 0, 0, 0, 0 };
Matrix<5, 5> P = { 100, 0, 0, 0, 0,
                   0, 100, 0, 0, 0,
                   0, 0, 100, 0, 0,
                   0, 0, 0, 100, 0,
                   0, 0, 0, 0, 10 };

float pos_process_noise = 0.001f;  // Was 0.01
float vel_process_noise = 0.05f;   // Was 0.5
float yaw_process_noise = 0.01f;   // Unchanged for now
Matrix<5, 5> Q = { pos_process_noise, 0, 0, 0, 0,
                   0, pos_process_noise, 0, 0, 0,
                   0, 0, vel_process_noise, 0, 0,
                   0, 0, 0, vel_process_noise, 0,
                   0, 0, 0, 0, yaw_process_noise };

float gps_pos_stddev = 1.5f;  // Std dev (m) was 5.0f
float gps_vel_stddev = 1.0f;  // Std dev (m/s)
Matrix<4, 4> R = { pow(gps_pos_stddev, 2), 0, 0, 0,
                   0, pow(gps_pos_stddev, 2), 0, 0,
                   0, 0, pow(gps_vel_stddev, 2), 0,
                   0, 0, 0, pow(gps_vel_stddev, 2) };

Matrix<4, 5> H = { 1, 0, 0, 0, 0,
                   0, 1, 0, 0, 0,
                   0, 0, 1, 0, 0,
                   0, 0, 0, 1, 0 };
Matrix<5, 5> I = { 1, 0, 0, 0, 0,
                   0, 1, 0, 0, 0,
                   0, 0, 1, 0, 0,
                   0, 0, 0, 1, 0,
                   0, 0, 0, 0, 1 };

// --- Coordinate Conversion Variables ---
const double EARTH_RADIUS_M = 6371000.0;
double origin_lat = 0.0;
double origin_lon = 0.0;
bool origin_set = false;

double last_raw_gps_lat = 0.0;
double last_raw_gps_lon = 0.0;
// bool has_raw_gps_data = false;

// --- Forward Declarations ---
void calibrateMPU6050();
void predictEKF(float ax_horizontal_body, float ay_horizontal_body, float gz_body_rads, float dt_val);  // Changed ax, ay inputs
void updateEKF(double gps_lat, double gps_lon, double gps_speed_mps, double gps_course_rad);
void latLonToMeters(double lat, double lon, double& north, double& east);
void metersToLatLon(double north, double east, double& lat, double& lon);
float getDistance(float flat1, float flon1, float flat2, float flon2);
void setStripColor(CRGB color);
void playTone(int frequency, int duration);
void playOutsideMelody();
float calculateDistanceLocal(float n1, float e1, float n2, float e2);


void setup() {
  Serial.begin(115200);
  pinMode(12, OUTPUT);
  pinMode(14, OUTPUT);
  while (!Serial) delay(10);  // Wait for serial connection
  Serial.println("GPS + MPU6050 EKF Fusion (Tilt Compensated)");

  pinMode(buzzer, OUTPUT);

  FastLED.addLeds<LED_TYPE, LED_PIN, COLOR_ORDER>(leds, NUM_LEDS);
  FastLED.setBrightness(BRIGHTNESS);
  setStripColor(CRGB::Orange);

  Serial.println("Initializing MPU6050...");
  Wire.begin();
  if (!mpu.begin()) {
    Serial.println("!!! Failed to find MPU6050 chip !!!");
    setStripColor(CRGB::Red);
    while (1) delay(10);
  }
  Serial.println("MPU6050 Found!");
  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_44_HZ);
  delay(100);

  calibrateMPU6050();  // Run calibration at startup

  // Initial Roll/Pitch Estimation (assuming device is flat and still after calibration)
  // Use a few averaged readings for stability if needed, or just one good one.
  if (mpu.getEvent(&a, &g, &temp)) {
    float initial_ax_cal = GET_RAW_ACCEL_X() + accel_x_offset;
    float initial_ay_cal = GET_RAW_ACCEL_Y() + accel_y_offset;
    float initial_az_cal = GET_RAW_ACCEL_Z() + accel_z_offset;  // Should be GRAVITY_MSS

    // atan2(y, x) for angle calc
    current_pitch_rad = atan2(-initial_ax_cal, sqrt(initial_ay_cal * initial_ay_cal + initial_az_cal * initial_az_cal));
    current_roll_rad = atan2(initial_ay_cal, initial_az_cal);  // Check signs based on axis def
                                                               // If az_cal isn't perfectly GRAVITY_MSS, alternative for roll:
    // current_roll_rad = atan2(initial_ay_cal, sqrt(initial_ax_cal * initial_ax_cal + initial_az_cal * initial_az_cal));
    // Choose the one that makes sense for your axis setup.
    // The atan2(ay, az) for roll is common when az is dominant (gravity).

    Serial.print("Initial Tilt: Roll(deg)=");
    Serial.print(current_roll_rad * RAD_TO_DEG, 2);
    Serial.print(" Pitch(deg)=");
    Serial.println(current_pitch_rad * RAD_TO_DEG, 2);
  } else {
    Serial.println("Failed to get initial MPU event for tilt init.");
  }


  gpsSerial.begin(GPS_BAUD, SERIAL_8N1, RXD2, TXD2);
  Serial.println("GPS Serial 2 started");

  last_imu_read_time = micros();
  Serial.println("Setup Complete. Waiting for GPS Fix to set Origin...");
  setStripColor(CRGB::Yellow);
}


void calibrateMPU6050() {
  Serial.println("\n--- MPU6050 Calibration ---");
  Serial.println("Place device flat and still. Starting in 3s...");
  delay(3000);
  Serial.println("Calibrating... DO NOT MOVE!");
  setStripColor(CRGB::Purple);

  double sum_ax = 0, sum_ay = 0, sum_az = 0;
  double sum_gx = 0, sum_gy = 0, sum_gz = 0;

  for (int i = 0; i < 100; i++) {  // Discard initial readings
    mpu.getEvent(&a, &g, &temp);
    delay(2);
  }

  for (int i = 0; i < MPU_CALIBRATION_SAMPLES; i++) {
    if (!mpu.getEvent(&a, &g, &temp)) {
      i--;
      delay(5);
      continue;
    }
    sum_ax += GET_RAW_ACCEL_X();
    sum_ay += GET_RAW_ACCEL_Y();
    sum_az += GET_RAW_ACCEL_Z();  // This should be reading ~GRAVITY_MSS if Z is up
    sum_gx += GET_RAW_GYRO_X_RADS();
    sum_gy += GET_RAW_GYRO_Y_RADS();
    sum_gz += GET_RAW_GYRO_Z_RADS();
    if (i % (MPU_CALIBRATION_SAMPLES / 10) == 0) Serial.print(".");
    delay(2);
  }
  Serial.println("\nCalibration Samples Collected.");
  setStripColor(CRGB::Black);

  accel_x_offset = -(sum_ax / MPU_CALIBRATION_SAMPLES);
  accel_y_offset = -(sum_ay / MPU_CALIBRATION_SAMPLES);
  // We want calibrated Z to be GRAVITY_MSS when flat and Z-axis is UP.
  // If raw GET_RAW_ACCEL_Z() reads 'val_at_1g', then offset = GRAVITY_MSS - val_at_1g.
  accel_z_offset = GRAVITY_MSS - (sum_az / MPU_CALIBRATION_SAMPLES);

  gyro_x_offset = -(sum_gx / MPU_CALIBRATION_SAMPLES);
  gyro_y_offset = -(sum_gy / MPU_CALIBRATION_SAMPLES);
  gyro_z_offset = -(sum_gz / MPU_CALIBRATION_SAMPLES);

  Serial.println("Calibration Complete.");
  Serial.println("Calculated Offsets (will be used):");
  Serial.print(" Accel X: ");
  Serial.print(accel_x_offset, 6);
  Serial.print(" Y: ");
  Serial.print(accel_y_offset, 6);
  Serial.print(" Z (to make it GRAVITY_MSS when Z-up): ");
  Serial.println(accel_z_offset, 6);
  Serial.print(" Gyro X(r/s): ");
  Serial.print(gyro_x_offset, 6);
  Serial.print(" Y(r/s): ");
  Serial.print(gyro_y_offset, 6);
  Serial.print(" Z(r/s): ");
  Serial.println(gyro_z_offset, 6);
  Serial.println("---------------------------");
}

void latLonToMeters(double lat, double lon, double& north, double& east) {
  if (!origin_set) {
    north = 0.0;
    east = 0.0;
    return;
  }
  double lat_rad = lat * DEG_TO_RAD;
  double lon_rad = lon * DEG_TO_RAD;
  double origin_lat_rad = origin_lat * DEG_TO_RAD;
  double origin_lon_rad = origin_lon * DEG_TO_RAD;
  north = EARTH_RADIUS_M * (lat_rad - origin_lat_rad);
  east = EARTH_RADIUS_M * (lon_rad - origin_lon_rad) * cos(origin_lat_rad);
}

void metersToLatLon(double north, double east, double& lat, double& lon) {
  if (!origin_set) {
    lat = 0.0;
    lon = 0.0;
    return;
  }
  double origin_lat_rad = origin_lat * DEG_TO_RAD;
  double origin_lon_rad = origin_lon * DEG_TO_RAD;
  double lat_rad = origin_lat_rad + north / EARTH_RADIUS_M;
  double lon_rad = origin_lon_rad + east / (EARTH_RADIUS_M * cos(origin_lat_rad));
  lat = lat_rad * RAD_TO_DEG;
  lon = lon_rad * RAD_TO_DEG;
}

float calculateDistanceLocal(float n1, float e1, float n2, float e2) {
  return sqrt(pow(n1 - n2, 2) + pow(e1 - e2, 2));
}

void loop() {
  while (gpsSerial.available() > 0) {
    if (gps.encode(gpsSerial.read()) && gps.location.isUpdated()) {
      if (gps.location.isValid()) {
        last_raw_gps_lat = gps.location.lat();
        last_raw_gps_lon = gps.location.lng();
        has_raw_gps_data = true;
      }
    }
  }

  current_time_micros = micros();
  dt = (current_time_micros - last_imu_read_time) / 1000000.0f;
  last_imu_read_time = current_time_micros;

  if (dt <= 0.0f || dt > 0.1f) dt = 0.01f;  // Prevent large dt or negative dt

  float accel_x_horizontal_body = 0.0f;
  float accel_y_horizontal_body = 0.0f;
  float gyro_z_body_calibrated_rads = 0.0f;

  if (mpu.getEvent(&a, &g, &temp)) {
    // Get calibrated sensor data based on USER_CONFIGURATIONS and offsets
    float accel_x_body_calibrated = GET_RAW_ACCEL_X() + accel_x_offset;
    float accel_y_body_calibrated = GET_RAW_ACCEL_Y() + accel_y_offset;
    float accel_z_body_calibrated = GET_RAW_ACCEL_Z() + accel_z_offset;  // This should be ~GRAVITY_MSS when flat, Z-up

    float gyro_x_body_calibrated_rads = GET_RAW_GYRO_X_RADS() + gyro_x_offset;
    float gyro_y_body_calibrated_rads = GET_RAW_GYRO_Y_RADS() + gyro_y_offset;
    gyro_z_body_calibrated_rads = GET_RAW_GYRO_Z_RADS() + gyro_z_offset;

    // --- Tilt Estimation (Complementary Filter) ---
    // Pitch from accelerometer (rotation around Y-axis of IMU)
    // Assumes ax_body_calibrated is forward, ay_body_calibrated is left, az_body_calibrated is up
    float pitch_acc_rad = atan2(-accel_x_body_calibrated, sqrt(accel_y_body_calibrated * accel_y_body_calibrated + accel_z_body_calibrated * accel_z_body_calibrated));
    // Roll from accelerometer (rotation around X-axis of IMU)
    float roll_acc_rad = atan2(accel_y_body_calibrated, accel_z_body_calibrated);
    // Simpler roll if Z is reliably GRAVITY_MSS and dominant:
    // float roll_acc_rad = atan2(accel_y_body_calibrated, accel_z_body_calibrated);

    // Gyro integration
    // Note: current_roll/pitch are updated by gyro rate for the *body* axes.
    // If gx is roll rate, gy is pitch rate as defined in USER_CONFIG
    current_roll_rad = GYRO_ALPHA_TILT * (current_roll_rad + gyro_x_body_calibrated_rads * dt) + (1.0f - GYRO_ALPHA_TILT) * roll_acc_rad;
    current_pitch_rad = GYRO_ALPHA_TILT * (current_pitch_rad + gyro_y_body_calibrated_rads * dt) + (1.0f - GYRO_ALPHA_TILT) * pitch_acc_rad;

    // --- Gravity Compensation ---
    // Remove gravity component from ax_body_calibrated and ay_body_calibrated
    // to get accelerations in the IMU's local horizontal plane.
    // g_on_x_body = g * sin(pitch)
    // g_on_y_body = -g * sin(roll) * cos(pitch)
    float grav_x_body = GRAVITY_MSS * sin(current_pitch_rad);
    float grav_y_body = -GRAVITY_MSS * sin(current_roll_rad) * cos(current_pitch_rad);  // Negative sign if roll is +ve for right-down

    accel_x_horizontal_body = accel_x_body_calibrated - grav_x_body;
    accel_y_horizontal_body = accel_y_body_calibrated - grav_y_body;


    if (origin_set) {
      predictEKF(accel_x_horizontal_body, accel_y_horizontal_body, gyro_z_body_calibrated_rads, dt);
    }
  } else {
    // Serial.println("Failed to get MPU event in loop");
  }

  if (has_raw_gps_data && gps.location.isValid() && gps.hdop.isValid() && gps.hdop.value() < 500) {  // HDOP < 5.0
    if (!origin_set) {
      if (gps.satellites.isValid() && gps.satellites.value() >= 4) {
        origin_lat = last_raw_gps_lat;
        origin_lon = last_raw_gps_lon;
        origin_set = true;
        x = { 0, 0, 0, 0, 0 };  // Reset EKF state to origin (0,0)
        // Re-initialize P based on GPS accuracy at origin setting
        P = { pow(gps_pos_stddev, 2), 0, 0, 0, 0,
              0, pow(gps_pos_stddev, 2), 0, 0, 0,
              0, 0, pow(gps_vel_stddev, 2), 0, 0,
              0, 0, 0, pow(gps_vel_stddev, 2), 0,
              0, 0, 0, 0, 1 };  // Initial yaw uncertainty (can be adjusted)

        Serial.print("EKF Origin Set: Lat=");
        Serial.print(origin_lat, 6);
        Serial.print(" Lon=");
        Serial.println(origin_lon, 6);
        Serial.print("  (Using ");
        Serial.print(gps.satellites.value());
        Serial.print(" satellites, HDOP: ");
        Serial.println(gps.hdop.value() / 100.0);

        latLonToMeters(initialLatitude, initialLongitude, boundary_center_north, boundary_center_east);
        boundary_center_calculated = true;
        Serial.print("Boundary Center Local: N=");
        Serial.print(boundary_center_north, 2);
        Serial.print(" E=");
        Serial.println(boundary_center_east, 2);
        setStripColor(CRGB::Green);  // Indicate origin set
      }
    }

    if (origin_set) {
      double gps_speed_mps = gps.speed.isValid() ? gps.speed.mps() : 0.0;
      // Use EKF yaw if GPS course is unreliable (e.g., low speed)
      double gps_course_rad = (gps.course.isValid() && gps_speed_mps > 0.5) ? (gps.course.deg() * DEG_TO_RAD) : x(4);
      updateEKF(last_raw_gps_lat, last_raw_gps_lon, gps_speed_mps, gps_course_rad);
    }
    // Don't reset has_raw_gps_data, keep last for display
  }

  if (origin_set && boundary_center_calculated) {
    double fused_north = x(0);
    double fused_east = x(1);
    double fused_lat, fused_lon;
    metersToLatLon(fused_north, fused_east, fused_lat, fused_lon);
    float distance = getDistance(fused_lat, fused_lon, initialLatitude, initialLongitude);

    if (distance <= maxDistance) {
      setStripColor(CRGB::Blue);  
      noTone(buzzer);
    } else {
      setStripColor(CRGB::Red);
      // tone(buzzer,700,1000);
    }

    static unsigned long lastPrintTime = 0;
    if (millis() - lastPrintTime > 500) {  // Reduced print interval for more data points during movement
      lastPrintTime = millis();

      // For easier machine parsing (e.g., CSV for spreadsheet)
      Serial.print("DATA,");
      Serial.print(millis());  // Timestamp
      Serial.print(",");
      Serial.print(dt, 4);  // dt
      Serial.print(",");

      // Raw GPS Data
      if (has_raw_gps_data) {
        Serial.print(last_raw_gps_lat, 6);
        Serial.print(",");
        Serial.print(last_raw_gps_lon, 6);
        Serial.print(",");
        if (gps.hdop.isValid()) Serial.print(gps.hdop.value() / 100.0, 1);
        else Serial.print("N/A");
        Serial.print(",");
        if (gps.satellites.isValid()) Serial.print(gps.satellites.value());
        else Serial.print("N/A");
        Serial.print(",");
        if (gps.speed.isValid()) Serial.print(gps.speed.mps(), 2);
        else Serial.print("N/A");
        Serial.print(",");
        if (gps.course.isValid()) Serial.print(gps.course.deg(), 1);
        else Serial.print("N/A");
        Serial.print(",");
      } else {
        Serial.print("N/A,N/A,N/A,N/A,N/A,N/A,");  // Placeholders for raw GPS if not available
      }

      // EKF State
      if (origin_set) {
        Serial.print(x(0), 2);
        Serial.print(",");  // N
        Serial.print(x(1), 2);
        Serial.print(",");  // E
        Serial.print(x(2), 3);
        Serial.print(",");  // Vel_N
        Serial.print(x(3), 3);
        Serial.print(",");  // Vel_E
        Serial.print(x(4) * RAD_TO_DEG, 1);
        Serial.print(",");  // Yaw
      } else {
        Serial.print("N/A,N/A,N/A,N/A,N/A,");  // Placeholders for EKF if origin not set
      }

      // Tilt Data
      Serial.print(current_roll_rad * RAD_TO_DEG, 1);
      Serial.print(",");
      Serial.print(current_pitch_rad * RAD_TO_DEG, 1);
      Serial.print(",");

      // GPS Update Flag
      Serial.print(ekf_updated_by_gps_this_cycle ? "1" : "0");  // 1 if EKF updated by GPS, 0 otherwise
      Serial.println();                                         // End of DATA line

      // --- Human-readable summary (optional, can be commented out if DATA line is enough) ---
      if (origin_set && boundary_center_calculated) {
        double fused_north_hr = x(0);  // Use _hr for human-readable local variables
        double fused_east_hr = x(1);
        double fused_lat_hr, fused_lon_hr;
        metersToLatLon(fused_north_hr, fused_east_hr, fused_lat_hr, fused_lon_hr);
        float distance_hr = getDistance(fused_lat_hr, fused_lon_hr, initialLatitude, initialLongitude);

        Serial.println("--- Status Update ---");
        if (has_raw_gps_data) {
          Serial.print(" Raw GPS: Lat=");
          Serial.print(last_raw_gps_lat, 6);
          Serial.print(" Lon=");
          Serial.print(last_raw_gps_lon, 6);
          Serial.print(" Spd(m/s)=");
          if (gps.speed.isValid()) Serial.print(gps.speed.mps(), 2);
          else Serial.print("N/A");
          Serial.print(" Crs(deg)=");
          if (gps.course.isValid()) Serial.print(gps.course.deg(), 1);
          else Serial.print("N/A");
          Serial.println();
          Serial.print("          HDOP=");
          if (gps.hdop.isValid()) Serial.print(gps.hdop.value() / 100.0, 1);
          else Serial.print("N/A");
          Serial.print(" Sats=");
          if (gps.satellites.isValid()) Serial.print(gps.satellites.value());
          else Serial.print("N/A");
          Serial.println();
        } else {
          Serial.println(" Raw GPS: Waiting for data...");
        }
        Serial.print(" Fused Pos: Lat=");
        Serial.print(fused_lat_hr, 6);
        Serial.print(" Lon=");
        Serial.println(fused_lon_hr, 6);
        Serial.print("            N=");
        Serial.print(fused_north_hr, 2);
        Serial.print(" E=");
        Serial.print(fused_east_hr, 2);
        Serial.print(" Vel_N=");
        Serial.print(x(2), 3);
        Serial.print(" Vel_E=");
        Serial.print(x(3), 3);
        Serial.print(" Yaw(deg)=");
        Serial.println(x(4) * RAD_TO_DEG, 1);
        Serial.print(" Tilt: Roll(deg)=");
        Serial.print(current_roll_rad * RAD_TO_DEG, 1);
        Serial.print(" Pitch(deg)=");
        Serial.println(current_pitch_rad * RAD_TO_DEG, 1);
        Serial.print(" Distance to Center: ");
        Serial.print(distance_hr, 2);
        Serial.println(" m");
        Serial.print(" Boundary Status: ");
        Serial.println(distance_hr <= maxDistance ? "INSIDE" : "OUTSIDE");
        Serial.print(" EKF GPS Update: ");
        Serial.println(ekf_updated_by_gps_this_cycle ? "YES" : "NO");
        Serial.println("---------------------");
      }
      // --- End of Human-readable summary ---

      // Reset the flag for the next cycle
      ekf_updated_by_gps_this_cycle = false;
    } else if (!origin_set) {  // Simplified blinking logic when origin not set
      static bool yellow_state = false;
      static unsigned long last_yellow_toggle = 0;
      if (millis() - last_yellow_toggle > 500) {
        setStripColor(yellow_state ? CRGB::Yellow : CRGB::Black);
        yellow_state = !yellow_state;
        last_yellow_toggle = millis();
      }
      static unsigned long lastWaitingMsg = 0;
      if (millis() - lastWaitingMsg > 2000) {
        Serial.println("Waiting for reliable GPS fix to set origin...");
        lastWaitingMsg = millis();
      }
    }
    delay(1);
  }
}

// EKF PREDICTION STEP
// ax_horizontal_body, ay_horizontal_body are accelerations in the IMU's body frame,
// but compensated for gravity (i.e., they are in the IMU's local horizontal plane).
// gz_body_rads is the yaw rate around the IMU's Z-axis (up).
void predictEKF(float ax_horizontal_body, float ay_horizontal_body, float gz_body_rads, float dt_val) {
  if (dt_val <= 0) return;

  float N = x(0), E = x(1), Vel_N = x(2), Vel_E = x(3), Yaw = x(4);
  float cosY = cos(Yaw), sinY = sin(Yaw);

  // Transform horizontal body accelerations to world frame (North-East)
  // Assumes ax_horizontal_body is "forward" and ay_horizontal_body is "left"
  // If ay_horizontal_body is "right", then ay_world term might need sign flip for sinY
  float ax_world = ax_horizontal_body * cosY - ay_horizontal_body * sinY;
  float ay_world = ax_horizontal_body * sinY + ay_horizontal_body * cosY;

  float N_pred = N + Vel_N * dt_val + 0.5f * ax_world * dt_val * dt_val;
  float E_pred = E + Vel_E * dt_val + 0.5f * ay_world * dt_val * dt_val;
  float Vel_N_pred = Vel_N + ax_world * dt_val;
  float Vel_E_pred = Vel_E + ay_world * dt_val;
  float Yaw_pred = Yaw + gz_body_rads * dt_val;

  while (Yaw_pred > PI) Yaw_pred -= 2.0f * PI;
  while (Yaw_pred < -PI) Yaw_pred += 2.0f * PI;

  x = { N_pred, E_pred, Vel_N_pred, Vel_E_pred, Yaw_pred };

  float dt2_half = 0.5f * dt_val * dt_val;
  // Derivatives of N_pred, E_pred, Vel_N_pred, Vel_E_pred with respect to Yaw
  float dN_dYaw = (-ax_horizontal_body * sinY - ay_horizontal_body * cosY) * dt2_half;
  float dE_dYaw = (ax_horizontal_body * cosY - ay_horizontal_body * sinY) * dt2_half;  // Error in original: should be (ax_cos - ay_sin) for E, this was (ax_sin + ay_cos)
  float dVn_dYaw = (-ax_horizontal_body * sinY - ay_horizontal_body * cosY) * dt_val;
  float dVe_dYaw = (ax_horizontal_body * cosY - ay_horizontal_body * sinY) * dt_val;  // Error in original

  // Re-check derivative signs. If ax_world = ax*c - ay*s and ay_world = ax*s + ay*c
  // d(ax_world)/dYaw = -ax*s - ay*c
  // d(ay_world)/dYaw =  ax*c - ay*s
  // So dN_dYaw = d(ax_world)/dYaw * 0.5*dt^2
  //    dE_dYaw = d(ay_world)/dYaw * 0.5*dt^2
  // These seem correct in the code now.

  Matrix<5, 5> F = { 1, 0, dt_val, 0, dN_dYaw,
                     0, 1, 0, dt_val, dE_dYaw,
                     0, 0, 1, 0, dVn_dYaw,
                     0, 0, 0, 1, dVe_dYaw,
                     0, 0, 0, 0, 1 };

  P = F * P * ~F + Q * dt_val;  // Scale Q by dt (variance = density * time)
}

void updateEKF(double gps_lat, double gps_lon, double gps_speed_mps, double gps_course_rad) {
  if (!origin_set) return;
  double gps_north, gps_east;
  latLonToMeters(gps_lat, gps_lon, gps_north, gps_east);

  double gps_vel_n = gps_speed_mps * cos(gps_course_rad);
  double gps_vel_e = gps_speed_mps * sin(gps_course_rad);

  Matrix<4, 1> z = { (float)gps_north, (float)gps_east, (float)gps_vel_n, (float)gps_vel_e };
  Matrix<4, 1> y = z - H * x;
  Matrix<5, 4> P_Ht = P * ~H;
  Matrix<4, 4> S = H * P_Ht + R;
  Matrix<4, 4> S_inv = Inverse(S);  // Make sure S is invertible
  Matrix<5, 4> K = P_Ht * S_inv;

  x = x + K * y;
  while (x(4) > PI) x(4) -= 2.0f * PI;
  while (x(4) < -PI) x(4) += 2.0f * PI;
  P = (I - K * H) * P;

  ekf_updated_by_gps_this_cycle = true;  // <<< SET THE FLAG HERE
}

float getDistance(float flat1, float flon1, float flat2, float flon2) {
  float dist_calc = 0;
  float dist_calc2 = 0;
  float diflat = 0;
  float diflon = 0;
  diflat = radians(flat2 - flat1);
  flat1 = radians(flat1);
  flat2 = radians(flat2);
  diflon = radians(flon2 - flon1);
  dist_calc = (sin(diflat / 2.0f) * sin(diflat / 2.0f));
  dist_calc2 = cos(flat1);
  dist_calc2 *= cos(flat2);
  dist_calc2 *= sin(diflon / 2.0f);
  dist_calc2 *= sin(diflon / 2.0f);
  dist_calc += dist_calc2;
  dist_calc = (2 * atan2(sqrt(dist_calc), sqrt(1.0f - dist_calc)));
  dist_calc *= EARTH_RADIUS_M;
  return dist_calc;
}

void setStripColor(CRGB color) {
  fill_solid(leds, NUM_LEDS, color);
  FastLED.show();
}
