// MODIFIED FOR TILT COMPENSATION, IMPROVED IMU HANDLING, AND POLYGON GEOFENCING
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
// ax_body: Should be acceleration in the device's FORWARD direction.
// ay_body: Should be acceleration in the device's LEFTWARD direction.
// az_body: Should be acceleration in the device's UPWARD direction.
// gx_body_rads: Gyro rate around device's FORWARD axis (Roll).
// gy_body_rads: Gyro rate around device's LEFTWARD axis (Pitch).
// gz_body_rads: Gyro rate around device's UPWARD axis (Yaw).

#define GET_RAW_ACCEL_X() (a.acceleration.x)
#define GET_RAW_ACCEL_Y() (a.acceleration.y)
#define GET_RAW_ACCEL_Z() (a.acceleration.z)

#define GET_RAW_GYRO_X_RADS() (g.gyro.x)
#define GET_RAW_GYRO_Y_RADS() (g.gyro.y)
#define GET_RAW_GYRO_Z_RADS() (g.gyro.z)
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

// --- Polygon Geofence Settings ---
const int NUM_VERTICES = 4;  // Number of vertices in your polygon
const float polygon[NUM_VERTICES][2] = {
  { 33.574133, 73.020811 },  // Vertex 1: Latitude, Longitude
  { 33.574286, 73.020894 },  // Vertex 2: Latitude, Longitude
  { 33.574162, 73.021185 }, // Vertex 3: Latitude, Longitude
  { 33.574016, 73.021040 }  // Vertex 4: Latitude, Longitude
  // Add more vertices if needed, and update NUM_VERTICES
};
bool current_geofence_status_inside = false;  // To store the current geofence status

//Buzzer
const int buzzer = 14;  // Pin for the buzzer

// --- MPU6050 Settings ---
Adafruit_MPU6050 mpu;
sensors_event_t a, g, temp;
const int MPU_CALIBRATION_SAMPLES = 1000;
const float GRAVITY_MSS = 9.80665f;

// --- Calibration Offsets ---
float accel_x_offset = 0.0f;
float accel_y_offset = 0.0f;
float accel_z_offset = 0.0f;
float gyro_x_offset = 0.0f;
float gyro_y_offset = 0.0f;
float gyro_z_offset = 0.0f;

// --- Tilt Estimation (Roll & Pitch) ---
float current_roll_rad = 0.0f;
float current_pitch_rad = 0.0f;
const float GYRO_ALPHA_TILT = 0.98f;

// --- Timing ---
unsigned long last_imu_read_time = 0;
unsigned long current_time_micros = 0;
float dt = 0.0f;

// --- EKF Variables ---
using namespace BLA;
Matrix<5, 1> x = { 0, 0, 0, 0, 0 };  // State: N, E, Vel_N, Vel_E, Yaw
Matrix<5, 5> P = { 100, 0, 0, 0, 0,
                   0, 100, 0, 0, 0,
                   0, 0, 100, 0, 0,
                   0, 0, 0, 100, 0,
                   0, 0, 0, 0, 10 };

float pos_process_noise = 0.001f;
float vel_process_noise = 0.05f;
float yaw_process_noise = 0.01f;
Matrix<5, 5> Q = { pos_process_noise, 0, 0, 0, 0,
                   0, pos_process_noise, 0, 0, 0,
                   0, 0, vel_process_noise, 0, 0,
                   0, 0, 0, vel_process_noise, 0,
                   0, 0, 0, 0, yaw_process_noise };

float gps_pos_stddev = 1.5f;
float gps_vel_stddev = 1.0f;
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
bool has_raw_gps_data = false;
bool ekf_updated_by_gps_this_cycle = false;

// --- Forward Declarations ---
void calibrateMPU6050();
void predictEKF(float ax_horizontal_body, float ay_horizontal_body, float gz_body_rads, float dt_val);
void updateEKF(double gps_lat, double gps_lon, double gps_speed_mps, double gps_course_rad);
void latLonToMeters(double lat, double lon, double& north, double& east);
void metersToLatLon(double north, double east, double& lat, double& lon);
bool isPointInPolygon(float lat_pt, float lon_pt);  // Changed to use float for consistency with polygon array type
void setStripColor(CRGB color);
void playTone(int frequency, int duration);
void playOutsideMelody();

// -------------------------------------------------------------------
// Ray Casting Algorithm to check if a point is inside a polygon
// point: (lat_pt, lon_pt)
// polygon: array of [lat, lon] vertices
// NUM_VERTICES: number of vertices in the polygon
// -------------------------------------------------------------------
bool isPointInPolygon(float lat_pt, float lon_pt) {
  bool inside = false;
  for (int i = 0, j = NUM_VERTICES - 1; i < NUM_VERTICES; j = i++) {
    float vertex_i_lat = polygon[i][0];
    float vertex_i_lon = polygon[i][1];
    float vertex_j_lat = polygon[j][0];
    float vertex_j_lon = polygon[j][1];

    if (((vertex_i_lon > lon_pt) != (vertex_j_lon > lon_pt)) && (lat_pt < (vertex_j_lat - vertex_i_lat) * (lon_pt - vertex_i_lon) / (vertex_j_lon - vertex_i_lon) + vertex_i_lat)) {
      inside = !inside;
    }
  }
  return inside;
}

void setup() {
  Serial.begin(115200);
  pinMode(12, OUTPUT);  // Geofence INSIDE indicator (e.g., LED)
  pinMode(14, OUTPUT);  // Geofence OUTSIDE indicator (e.g., Buzzer)
  digitalWrite(12, LOW);
  digitalWrite(14, LOW);

  while (!Serial) delay(10);
  Serial.println("GPS + MPU6050 EKF Polygon Geofencing (Tilt Compensated)");

  pinMode(buzzer, OUTPUT);  // Already done by pinMode(14, OUTPUT) if buzzer is pin 14

  FastLED.addLeds<LED_TYPE, LED_PIN, COLOR_ORDER>(leds, NUM_LEDS);
  FastLED.setBrightness(BRIGHTNESS);
  setStripColor(CRGB::Orange);  // Initializing color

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

  calibrateMPU6050();

  if (mpu.getEvent(&a, &g, &temp)) {
    float initial_ax_cal = GET_RAW_ACCEL_X() + accel_x_offset;
    float initial_ay_cal = GET_RAW_ACCEL_Y() + accel_y_offset;
    float initial_az_cal = GET_RAW_ACCEL_Z() + accel_z_offset;
    current_pitch_rad = atan2(-initial_ax_cal, sqrt(initial_ay_cal * initial_ay_cal + initial_az_cal * initial_az_cal));
    current_roll_rad = atan2(initial_ay_cal, initial_az_cal);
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
  setStripColor(CRGB::Yellow);  // Waiting for origin
}


void calibrateMPU6050() {
  Serial.println("\n--- MPU6050 Calibration ---");
  Serial.println("Place device flat and still. Starting in 3s...");
  delay(3000);
  Serial.println("Calibrating... DO NOT MOVE!");

  double sum_ax = 0, sum_ay = 0, sum_az = 0;
  double sum_gx = 0, sum_gy = 0, sum_gz = 0;

  for (int i = 0; i < 100; i++) {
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
    sum_az += GET_RAW_ACCEL_Z();
    sum_gx += GET_RAW_GYRO_X_RADS();
    sum_gy += GET_RAW_GYRO_Y_RADS();
    sum_gz += GET_RAW_GYRO_Z_RADS();
    if (i % (MPU_CALIBRATION_SAMPLES / 10) == 0) Serial.print(".");
    delay(2);
  }
  Serial.println("\nCalibration Samples Collected.");

  accel_x_offset = -(sum_ax / MPU_CALIBRATION_SAMPLES);
  accel_y_offset = -(sum_ay / MPU_CALIBRATION_SAMPLES);
  accel_z_offset = GRAVITY_MSS - (sum_az / MPU_CALIBRATION_SAMPLES);
  gyro_x_offset = -(sum_gx / MPU_CALIBRATION_SAMPLES);
  gyro_y_offset = -(sum_gy / MPU_CALIBRATION_SAMPLES);
  gyro_z_offset = -(sum_gz / MPU_CALIBRATION_SAMPLES);

  Serial.println("Calibration Complete. Offsets:");
  Serial.print(" Accel X:");
  Serial.print(accel_x_offset, 6);
  Serial.print(" Y:");
  Serial.print(accel_y_offset, 6);
  Serial.print(" Z:");
  Serial.println(accel_z_offset, 6);
  Serial.print(" Gyro X:");
  Serial.print(gyro_x_offset, 6);
  Serial.print(" Y:");
  Serial.print(gyro_y_offset, 6);
  Serial.print(" Z:");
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
  if (dt <= 0.0f || dt > 0.1f) dt = 0.01f;

  float accel_x_horizontal_body = 0.0f;
  float accel_y_horizontal_body = 0.0f;
  float gyro_z_body_calibrated_rads = 0.0f;

  if (mpu.getEvent(&a, &g, &temp)) {
    float accel_x_body_calibrated = GET_RAW_ACCEL_X() + accel_x_offset;
    float accel_y_body_calibrated = GET_RAW_ACCEL_Y() + accel_y_offset;
    float accel_z_body_calibrated = GET_RAW_ACCEL_Z() + accel_z_offset;
    float gyro_x_body_calibrated_rads = GET_RAW_GYRO_X_RADS() + gyro_x_offset;
    float gyro_y_body_calibrated_rads = GET_RAW_GYRO_Y_RADS() + gyro_y_offset;
    gyro_z_body_calibrated_rads = GET_RAW_GYRO_Z_RADS() + gyro_z_offset;

    float pitch_acc_rad = atan2(-accel_x_body_calibrated, sqrt(accel_y_body_calibrated * accel_y_body_calibrated + accel_z_body_calibrated * accel_z_body_calibrated));
    float roll_acc_rad = atan2(accel_y_body_calibrated, accel_z_body_calibrated);
    current_roll_rad = GYRO_ALPHA_TILT * (current_roll_rad + gyro_x_body_calibrated_rads * dt) + (1.0f - GYRO_ALPHA_TILT) * roll_acc_rad;
    current_pitch_rad = GYRO_ALPHA_TILT * (current_pitch_rad + gyro_y_body_calibrated_rads * dt) + (1.0f - GYRO_ALPHA_TILT) * pitch_acc_rad;

    float grav_x_body = GRAVITY_MSS * sin(current_pitch_rad);
    float grav_y_body = -GRAVITY_MSS * sin(current_roll_rad) * cos(current_pitch_rad);
    accel_x_horizontal_body = accel_x_body_calibrated - grav_x_body;
    accel_y_horizontal_body = accel_y_body_calibrated - grav_y_body;

    if (origin_set) {
      predictEKF(accel_x_horizontal_body, accel_y_horizontal_body, gyro_z_body_calibrated_rads, dt);
    }
  }

  if (has_raw_gps_data && gps.location.isValid() && gps.hdop.isValid() && gps.hdop.value() < 500) {
    if (!origin_set) {
      if (gps.satellites.isValid() && gps.satellites.value() >= 4) {
        origin_lat = last_raw_gps_lat;
        origin_lon = last_raw_gps_lon;
        origin_set = true;
        x = { 0, 0, 0, 0, 0 };
        P = { pow(gps_pos_stddev, 2), 0, 0, 0, 0,
              0, pow(gps_pos_stddev, 2), 0, 0, 0,
              0, 0, pow(gps_vel_stddev, 2), 0, 0,
              0, 0, 0, pow(gps_vel_stddev, 2), 0,
              0, 0, 0, 0, 1 };
        Serial.print("EKF Origin Set: Lat=");
        Serial.print(origin_lat, 6);
        Serial.print(" Lon=");
        Serial.println(origin_lon, 6);
        Serial.print("  (Using ");
        Serial.print(gps.satellites.value());
        Serial.print(" sats, HDOP: ");
        Serial.println(gps.hdop.value() / 100.0);
        setStripColor(CRGB::Green);  // Origin set
      }
    }
    if (origin_set) {
      double gps_speed_mps = gps.speed.isValid() ? gps.speed.mps() : 0.0;
      double gps_course_rad = (gps.course.isValid() && gps_speed_mps > 0.5) ? (gps.course.deg() * DEG_TO_RAD) : x(4);
      updateEKF(last_raw_gps_lat, last_raw_gps_lon, gps_speed_mps, gps_course_rad);
    }
  }

  if (origin_set) {
    double fused_north_ekf = x(0);
    double fused_east_ekf = x(1);
    double current_fused_lat, current_fused_lon;
    metersToLatLon(fused_north_ekf, fused_east_ekf, current_fused_lat, current_fused_lon);

    // Perform polygon geofence check
    current_geofence_status_inside = isPointInPolygon(static_cast<float>(current_fused_lat), static_cast<float>(current_fused_lon));

    if (current_geofence_status_inside) {
      digitalWrite(12, HIGH);     // Pin 12 for INSIDE indication
      digitalWrite(buzzer, LOW);  // Pin 14/buzzer LOW
      // Optional: Change LED color for INSIDE
      // if (leds[0] != CRGB::Blue) setStripColor(CRGB::Blue);
    } else {
      digitalWrite(buzzer, HIGH);  // Pin 14/buzzer for OUTSIDE indication
      digitalWrite(12, LOW);       // Pin 12 LOW
      // Optional: Change LED color for OUTSIDE
      // if (leds[0] != CRGB::Purple) setStripColor(CRGB::Purple);
      // playOutsideMelody(); // Optional: Play melody when outside
    }
  }


  static unsigned long lastPrintTime = 0;
  if (millis() - lastPrintTime > 300) {
    lastPrintTime = millis();

    Serial.print("DATA,");
    Serial.print(millis());
    Serial.print(",");
    Serial.print(dt, 4);
    Serial.print(",");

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
      Serial.print("N/A,N/A,N/A,N/A,N/A,N/A,");
    }

    if (origin_set) {
      Serial.print(x(0), 2);
      Serial.print(",");
      Serial.print(x(1), 2);
      Serial.print(",");
      Serial.print(x(2), 3);
      Serial.print(",");
      Serial.print(x(3), 3);
      Serial.print(",");
      Serial.print(x(4) * RAD_TO_DEG, 1);
      Serial.print(",");
    } else {
      Serial.print("N/A,N/A,N/A,N/A,N/A,");
    }

    Serial.print(current_roll_rad * RAD_TO_DEG, 1);
    Serial.print(",");
    Serial.print(current_pitch_rad * RAD_TO_DEG, 1);
    Serial.print(",");
    Serial.print(ekf_updated_by_gps_this_cycle ? "1" : "0");
    Serial.print(",");
    Serial.print(origin_set ? (current_geofence_status_inside ? "1" : "0") : "N/A");  // Polygon status
    Serial.println();

    if (origin_set) {
      double fused_north_hr = x(0);
      double fused_east_hr = x(1);
      double fused_lat_hr, fused_lon_hr;
      metersToLatLon(fused_north_hr, fused_east_hr, fused_lat_hr, fused_lon_hr);
      // For the human-readable section, re-check polygon status with _hr variables for clarity
      bool is_inside_polygon_hr = isPointInPolygon(static_cast<float>(fused_lat_hr), static_cast<float>(fused_lon_hr));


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
      Serial.print(" Polygon Status: ");
      Serial.println(is_inside_polygon_hr ? "INSIDE" : "OUTSIDE");
      Serial.print(" EKF GPS Update: ");
      Serial.println(ekf_updated_by_gps_this_cycle ? "YES" : "NO");
      Serial.println("---------------------");

      if (is_inside_polygon_hr) {
        if (leds[0] != CRGB::Blue && leds[0] != CRGB::Green) setStripColor(CRGB::Blue);  // Green is for origin set, then blue for inside
      } else {
        if (leds[0] != CRGB::Purple && leds[0] != CRGB::Green) setStripColor(CRGB::Purple);
      }
    }
    ekf_updated_by_gps_this_cycle = false;
  } else if (!origin_set) {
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


void predictEKF(float ax_horizontal_body, float ay_horizontal_body, float gz_body_rads, float dt_val) {
  if (dt_val <= 0) return;
  float N = x(0), E = x(1), Vel_N = x(2), Vel_E = x(3), Yaw = x(4);
  float cosY = cos(Yaw), sinY = sin(Yaw);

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
  float dN_dYaw = (-ax_horizontal_body * sinY - ay_horizontal_body * cosY) * dt2_half;
  float dE_dYaw = (ax_horizontal_body * cosY - ay_horizontal_body * sinY) * dt2_half;
  float dVn_dYaw = (-ax_horizontal_body * sinY - ay_horizontal_body * cosY) * dt_val;
  float dVe_dYaw = (ax_horizontal_body * cosY - ay_horizontal_body * sinY) * dt_val;

  Matrix<5, 5> F = { 1, 0, dt_val, 0, dN_dYaw,
                     0, 1, 0, dt_val, dE_dYaw,
                     0, 0, 1, 0, dVn_dYaw,
                     0, 0, 0, 1, dVe_dYaw,
                     0, 0, 0, 0, 1 };
  P = F * P * ~F + Q * dt_val;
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
  Matrix<4, 4> S_inv = Inverse(S);
  Matrix<5, 4> K = P_Ht * S_inv;

  x = x + K * y;
  while (x(4) > PI) x(4) -= 2.0f * PI;
  while (x(4) < -PI) x(4) += 2.0f * PI;
  P = (I - K * H) * P;
  ekf_updated_by_gps_this_cycle = true;
}

void setStripColor(CRGB color) {
  fill_solid(leds, NUM_LEDS, color);
  FastLED.show();
}

void playTone(int frequency, int duration) {
  tone(buzzer, frequency);
  delay(duration);
  noTone(buzzer);
  delay(50);
}

void playOutsideMelody() {
  playTone(659, 300);
  playTone(784, 300);
  playTone(880, 300);
  playTone(784, 300);
  playTone(659, 300);
  playTone(523, 300);
  playTone(587, 300);
  playTone(659, 300);
  delay(500);
  playTone(784, 300);
  playTone(880, 300);
  playTone(988, 400);
}