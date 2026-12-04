// imu_logger_v1 : 학습 데이터 수집용 (라벨 있음).  9축 BNO08x 1개 + 6축 ISM330DLC 2개 -> SD 카드.
//   라벨(동작 번호)은 PC 의 파이썬 UI(imu_label_gui_v1.py) 버튼으로 바꾸고, 데이터는 아두이노가 SD 에 직접 저장한다.
//
// 동작 순서:  전원 ON -> (센서 3개 준비될 때까지 초록 LED) -> 대기(LED 꺼짐)
//             스위치 ON(내림) 또는 UI 의 START -> 캘리브레이션(초록): 센서 3개가 모두 연결·데이터 수신되고 + 2초 이상 가만히 있으면 완료
//             -> 녹화(빨강 상시) -> 스위치 OFF(올림) 또는 UI 의 STOP -> 파일 닫기(저장) -> 대기
//   전원을 켤 때 스위치가 이미 내려가 있으면 시작하지 않음 (한 번 올렸다가 내려야 시작)
// LED:  빨강 상시 = 녹화 | 초록 = 캘리브레이션(및 전원 직후 센서 준비) | 파랑 = SD 카드 불량
//       빨강 빠른 깜빡임(0.1초) = 그 밖의 예상치 못한 오류 (센서 연결 끊김/초기화 실패 등).  스위치를 올리면 장치가 다시 시작됨
// 시리얼(115200) 명령:  0~5 = 라벨 (0 IDLE, 1 CW turn walk, 2 CCW turn walk, 3 Stairs up, 4 Stairs down, 5 Sit-to-stand)
//                       r = 시작(스위치 내림과 같음), x = 종료(스위치 올림과 같음)
// 시리얼 출력: 1초마다 'S,mode,label,switch,bnoHz,ism1Hz,ism2Hz,sdOk,rows,file,err'   mode: 0 초기화 1 대기 2 캘리브레이션 3 녹화
//              그 밖의 '#' 줄은 안내, '!' 줄은 오류
// 파일: TRN0001.CSV, TRN0002.CSV ...  (녹화 시작마다 새 파일).  '#' 로 시작하는 줄은 설명/캘리브레이션 결과: pd.read_csv(file, comment='#')
// CSV 컬럼(23열): time_ms(녹화 시작 후), BNO acc_xyz(g) gyro_xyz(dps) mag_xyz(uT), ISM1 acc_xyz gyro_xyz, ISM2 acc_xyz gyro_xyz, label
//   기록 주기 50 Hz 고정, 값은 센서 최신 값 유지. ISM 자이로는 캘리브레이션 때 구한 bias 를 뺀 값 (bias 는 파일 첫 줄들에 기록)
//
// 연결 (MEGA 2560)
//   I2C: SDA=20, SCL=21 -> PCA9306 -> TCA9548A(0x70).  CH0 = ISM330DLC #1, CH1 = ISM330DLC #2, CH4 = BNO08x (PS0=PS1=GND)
//   SD 모듈: MISO=50, MOSI=51, SCK=52, CS=53
//   LED: 핀 9 파랑(LED1), 핀 10 초록(LED2), 핀 11 빨강(LED3)  각각 220옴 -> LED -> GND
//   스위치: 가운데 단자 -> GND, 한쪽 끝 단자 -> 핀 22 (내렸을 때 핀 22 가 GND 와 연결)
#include <Wire.h>
#include <SPI.h>
#include <SD.h>
#include <math.h>
#include <Adafruit_BNO08x.h>

// ---------- 설정 ----------
const uint8_t  SD_CS = 53, SWITCH_PIN = 22;
const uint8_t  SWITCH_ON_LEVEL = LOW;                 // 스위치를 "내렸을 때" 핀 22 의 값 (반대로 배선했으면 HIGH)
const uint8_t  LED_B = 9, LED_G = 10, LED_R = 11;
const uint8_t  TCA_ADDR = 0x70;
const uint8_t  CH_ISM1 = 0, CH_ISM2 = 1, CH_BNO = 4;
const uint16_t LOG_HZ = 50, TICK_MS = 1000 / LOG_HZ;
const uint16_t CAL_MS = 2000;                         // 가만히 있어야 하는 시간 (이보다 길어질 수 있음)
const uint16_t CAL_MIN_SAMPLES = 100;                 // ISM 당 최소 샘플 수
const float    STILL_DPS = 5.0f;                      // 캘리브레이션 중 자이로 크기가 이보다 크면 "움직임" -> 2초를 처음부터 다시
const uint32_t CAL_GIVEUP_MS = 15000;                 // 센서가 다 준비된 뒤 이 시간 안에 못 가만히 있으면 bias 없이 그냥 녹화 시작 (파일에 기록)
const uint32_t CAL_NOSENSOR_MS = 20000;               // 캘리브레이션 중 센서가 이 시간 동안 안 잡히면 오류
const uint16_t STALE_MS = 1000;                       // 센서 데이터가 이 시간 동안 없으면 "연결 끊김" 오류
const uint16_t FLUSH_MS = 1000;
const float    G_MS2 = 9.80665f;

// ---------- 상태 ----------
enum Mode : uint8_t { M_INIT = 0, M_IDLE = 1, M_CAL = 2, M_REC = 3 };
Mode mode = M_INIT;
uint8_t errCode = 0;          // 0 없음, 1 BNO 끊김, 2 ISM1 끊김, 3 ISM2 끊김
bool sdFault = false;
uint8_t label = 0;
bool swOn = false, swRaw = false, runReq = false;
uint32_t swChangeMs = 0;

// 재시작 횟수 (소프트 재시작해도 SRAM 값이 유지되도록 .noinit)
uint8_t bootMagic __attribute__((section(".noinit")));
uint8_t bootFails __attribute__((section(".noinit")));

void(*resetFunc)(void) = 0;   // 주소 0 으로 점프 = 스케치 재시작

// ---------- LED ----------
void ledUpdate() {
  uint32_t t = millis();
  bool r = false, g = false, b = false;
  if (errCode) r = ((t / 100) & 1);
  else if (sdFault) b = true;
  else if (mode == M_INIT || mode == M_CAL) g = true;
  else if (mode == M_REC) r = true;
  digitalWrite(LED_R, r); digitalWrite(LED_G, g); digitalWrite(LED_B, b);
}

void restartAndRetry(const __FlashStringHelper *why) {
  Serial.print(F("! ")); Serial.print(why); Serial.println(F(" -> 재시작해서 다시 시도"));
  Serial.flush();
  if (bootFails < 250) bootFails++;
  uint32_t t0 = millis();
  while (millis() - t0 < 1500) {                       // 반복해서 실패하면(3회~) 빨강 깜빡임으로 알림
    if (bootFails >= 3) { errCode = 4; } else { errCode = 0; }
    ledUpdate(); delay(10);
  }
  resetFunc();
}

// ---------- I2C / TCA9548A ----------
bool tcaSelect(uint8_t ch) {
  Wire.beginTransmission(TCA_ADDR); Wire.write((uint8_t)(1 << ch));
  return Wire.endTransmission() == 0;
}
bool i2cWr(uint8_t a, uint8_t reg, uint8_t val) {
  Wire.beginTransmission(a); Wire.write(reg); Wire.write(val); return Wire.endTransmission() == 0;
}
bool i2cRd(uint8_t a, uint8_t reg, uint8_t *buf, uint8_t n) {
  Wire.beginTransmission(a); Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(a, n) != n) return false;
  for (uint8_t i = 0; i < n; i++) buf[i] = Wire.read();
  return true;
}

// ---------- 센서 공통 (0 = BNO, 1 = ISM1, 2 = ISM2) ----------
uint32_t lastMs[3] = {0, 0, 0};       // 마지막으로 새 데이터가 들어온 시각
uint16_t hzCnt[3]  = {0, 0, 0};       // 1초 동안 들어온 샘플 수 (상태 표시용)
uint16_t cnt[3]    = {0, 0, 0};       // 시작 확인용 샘플 수

// 캘리브레이션 수집
bool  calAcc = false, calMoved = false;
float calSum[2][3];
uint16_t calN[2];
float gyroBias[2][3] = {{0, 0, 0}, {0, 0, 0}};
bool  biasApplied = false;

// ---------- ISM330DLC ----------
const uint8_t REG_WHO_AM_I = 0x0F, REG_CTRL1_XL = 0x10, REG_CTRL2_G = 0x11, REG_CTRL3_C = 0x12, REG_STATUS = 0x1E, REG_OUT_G = 0x22;
const float ACC_G_PER_LSB = 0.000122f;   // +-4 g
const float GYR_DPS_PER_LSB = 0.0175f;   // +-500 dps
uint8_t ismCh[2]   = {CH_ISM1, CH_ISM2};
uint8_t ismAddr[2] = {0, 0};
bool    ismOk[2]   = {false, false};
float   ismV[2][6] = {{0}, {0}};         // ax ay az gx gy gz

void ismInit(uint8_t i, const char *name) {
  if (!tcaSelect(ismCh[i])) { Serial.print(F("! TCA 채널 선택 실패: ")); Serial.println(name); return; }
  for (uint8_t a = 0x6A; a <= 0x6B && !ismAddr[i]; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) ismAddr[i] = a;
  }
  if (!ismAddr[i]) { Serial.print(F("! ")); Serial.print(name); Serial.println(F(" 0x6A/0x6B 없음: 채널·배선·전원 확인")); return; }
  uint8_t who = 0; i2cRd(ismAddr[i], REG_WHO_AM_I, &who, 1);
  Serial.print(F("# ")); Serial.print(name); Serial.print(F(" addr 0x")); Serial.print(ismAddr[i], HEX);
  Serial.print(F(" WHO_AM_I 0x")); Serial.println(who, HEX);
  i2cWr(ismAddr[i], REG_CTRL3_C, 0x44);    // BDU=1, IF_INC=1
  i2cWr(ismAddr[i], REG_CTRL1_XL, 0x48);   // 104 Hz, +-4 g
  i2cWr(ismAddr[i], REG_CTRL2_G, 0x44);    // 104 Hz, +-500 dps
  ismOk[i] = true;
}
void ismPoll(uint8_t i) {
  if (!ismOk[i]) return;
  tcaSelect(ismCh[i]);
  uint8_t st;
  if (!i2cRd(ismAddr[i], REG_STATUS, &st, 1) || (st & 0x03) != 0x03) return;
  uint8_t b[12];
  if (!i2cRd(ismAddr[i], REG_OUT_G, b, 12)) return;
  int16_t r[6];
  for (uint8_t k = 0; k < 6; k++) r[k] = (int16_t)(b[2 * k] | (b[2 * k + 1] << 8));
  ismV[i][0] = r[3] * ACC_G_PER_LSB; ismV[i][1] = r[4] * ACC_G_PER_LSB; ismV[i][2] = r[5] * ACC_G_PER_LSB;
  ismV[i][3] = r[0] * GYR_DPS_PER_LSB; ismV[i][4] = r[1] * GYR_DPS_PER_LSB; ismV[i][5] = r[2] * GYR_DPS_PER_LSB;
  lastMs[i + 1] = millis(); hzCnt[i + 1]++; cnt[i + 1]++;
  if (calAcc) {
    float m2 = 0;
    for (uint8_t k = 0; k < 3; k++) { calSum[i][k] += ismV[i][3 + k]; m2 += ismV[i][3 + k] * ismV[i][3 + k]; }
    calN[i]++;
    if (m2 > STILL_DPS * STILL_DPS) calMoved = true;
  }
}

// ---------- BNO08x ----------
Adafruit_BNO08x bno08x(-1);
sh2_SensorValue_t evt;
bool bnoOk = false;
float bv[9] = {0};                 // ax ay az (g), gx gy gz (dps), mx my mz (uT)

bool bnoEnable() {
  bool a = bno08x.enableReport(SH2_ACCELEROMETER, 10000);
  bool g = bno08x.enableReport(SH2_GYROSCOPE_CALIBRATED, 10000);
  bool m = bno08x.enableReport(SH2_MAGNETIC_FIELD_CALIBRATED, 20000);
  Serial.print(F("# BNO enableReport  acc=")); Serial.print(a); Serial.print(F(" gyro=")); Serial.print(g); Serial.print(F(" mag=")); Serial.println(m);
  return a && g;                        // mag 는 실패해도 계속 진행
}
void bnoPoll() {
  if (!bnoOk) return;
  tcaSelect(CH_BNO);
  if (bno08x.wasReset()) bnoEnable();
  while (bno08x.getSensorEvent(&evt)) {
    switch (evt.sensorId) {
      case SH2_ACCELEROMETER:
        bv[0] = evt.un.accelerometer.x / G_MS2; bv[1] = evt.un.accelerometer.y / G_MS2; bv[2] = evt.un.accelerometer.z / G_MS2;
        lastMs[0] = millis(); hzCnt[0]++; cnt[0]++; break;
      case SH2_GYROSCOPE_CALIBRATED:
        bv[3] = evt.un.gyroscope.x * 57.29578f; bv[4] = evt.un.gyroscope.y * 57.29578f; bv[5] = evt.un.gyroscope.z * 57.29578f;
        if (calAcc && (bv[3] * bv[3] + bv[4] * bv[4] + bv[5] * bv[5]) > STILL_DPS * STILL_DPS) calMoved = true;
        break;
      case SH2_MAGNETIC_FIELD_CALIBRATED:
        bv[6] = evt.un.magneticField.x; bv[7] = evt.un.magneticField.y; bv[8] = evt.un.magneticField.z; break;
      default: break;
    }
  }
}
void pollAll() { ismPoll(0); ismPoll(1); bnoPoll(); }

bool allFresh(uint32_t now) {
  for (uint8_t i = 0; i < 3; i++) if (now - lastMs[i] > STALE_MS) return false;
  return true;
}

// ---------- SD ----------
File logFile;
char fileName[13] = "-";
uint32_t recStartMs = 0, lastFlush = 0, nextTick = 0, rows = 0, calStartMs = 0, calReadyMs = 0, calWinMs = 0;

bool sdBegin() { return SD.begin(SD_CS); }

char* putF(char* p, float v, uint8_t dec) {        // 소수 dec 자리 (1~3) 문자열, float 출력 함수 없이
  long den = (dec == 3) ? 1000 : (dec == 2 ? 100 : 10);
  long x = lroundf(v * den);
  if (x < 0) { *p++ = '-'; x = -x; }
  p += sprintf(p, "%ld", x / den);
  *p++ = '.';
  long r = x % den;
  for (long d = den / 10; d > 0; d /= 10) *p++ = '0' + (r / d) % 10;
  return p;
}

void startCalibration() {
  mode = M_CAL; calStartMs = millis(); calReadyMs = 0; calWinMs = 0; calMoved = false;
  for (uint8_t i = 0; i < 2; i++) { calN[i] = 0; for (uint8_t k = 0; k < 3; k++) calSum[i][k] = 0; }
  calAcc = true; biasApplied = false;
  Serial.println(F("# 캘리브레이션: 센서를 가만히 (센서 3개가 모두 연결되면 2초 측정)"));
}

void startRecording() {
  calAcc = false;
  for (uint16_t n = 1; n < 10000; n++) {
    sprintf(fileName, "TRN%04u.CSV", n);
    if (!SD.exists(fileName)) break;
  }
  logFile = SD.open(fileName, FILE_WRITE);
  if (!logFile) { sdFault = true; mode = M_IDLE; runReq = false; Serial.println(F("! SD 파일 열기 실패")); return; }
  logFile.println(F("# imu_logger_v1  labeled  50Hz sample-and-hold  units: acc g, gyro dps, mag uT"));
  logFile.print(F("# gyro_bias_dps (ISM gyro 에서 이미 뺀 값, ")); logFile.print(biasApplied ? F("적용됨") : F("적용 안 됨: 가만히 있지 못해 bias=0")); logFile.println(')');
  for (uint8_t i = 0; i < 2; i++) {
    logFile.print(F("# ism")); logFile.print(i + 1); logFile.print(F(" bias ")); 
    char b[40]; char *p = b;
    for (uint8_t k = 0; k < 3; k++) { p = putF(p, gyroBias[i][k], 3); *p++ = (k < 2) ? ' ' : '\n'; }
    logFile.write((uint8_t*)b, p - b);
  }
  logFile.println(F("# label: 0 IDLE | 1 CW turn walk | 2 CCW turn walk | 3 Stairs up | 4 Stairs down | 5 Sit-to-stand"));
  logFile.println(F("time_ms,bno_ax,bno_ay,bno_az,bno_gx,bno_gy,bno_gz,bno_mx,bno_my,bno_mz,i1_ax,i1_ay,i1_az,i1_gx,i1_gy,i1_gz,i2_ax,i2_ay,i2_az,i2_gx,i2_gy,i2_gz,label"));
  recStartMs = millis(); lastFlush = recStartMs; nextTick = recStartMs; rows = 0;
  mode = M_REC;
  Serial.print(F("# REC 시작 ")); Serial.println(fileName);
}

void stopRecording() {
  logFile.close();
  mode = M_IDLE;
  Serial.print(F("# REC 종료 ")); Serial.print(fileName); Serial.print(F(" rows=")); Serial.println(rows);
}

void writeRow(uint32_t tickMs) {
  char buf[260]; char *p = buf;
  p += sprintf(p, "%lu", tickMs - recStartMs);
  for (uint8_t i = 0; i < 9; i++) { *p++ = ','; p = putF(p, bv[i], i < 3 ? 3 : (i < 6 ? 2 : 1)); }
  for (uint8_t s = 0; s < 2; s++)
    for (uint8_t i = 0; i < 6; i++) {
      *p++ = ',';
      p = putF(p, i < 3 ? ismV[s][i] : ismV[s][i] - gyroBias[s][i - 3], i < 3 ? 3 : 2);
    }
  p += sprintf(p, ",%u\n", label);
  if (logFile.write((uint8_t*)buf, p - buf) == 0) {      // 쓰기 실패 = SD 불량
    sdFault = true; logFile.close(); mode = M_IDLE; runReq = false;
    Serial.println(F("! SD 쓰기 실패 -> 녹화 중단"));
    return;
  }
  rows++;
}

// ---------- 상태 출력 ----------
uint32_t lastStatusMs = 0;
void printStatus(uint32_t now) {
  if (now - lastStatusMs < 1000) return;
  lastStatusMs = now;
  Serial.print(F("S,")); Serial.print((uint8_t)mode); Serial.print(','); Serial.print(label); Serial.print(','); Serial.print(swOn); Serial.print(',');
  Serial.print(hzCnt[0]); Serial.print(','); Serial.print(hzCnt[1]); Serial.print(','); Serial.print(hzCnt[2]); Serial.print(',');
  Serial.print(!sdFault); Serial.print(','); Serial.print(rows); Serial.print(','); Serial.print(mode == M_REC ? fileName : "-"); Serial.print(',');
  Serial.println(errCode);
  hzCnt[0] = hzCnt[1] = hzCnt[2] = 0;
}

// ---------- setup / loop ----------
void setup() {
  pinMode(LED_R, OUTPUT); pinMode(LED_G, OUTPUT); pinMode(LED_B, OUTPUT);
  pinMode(53, OUTPUT);                                   // MEGA 하드웨어 SS 핀: SD 사용 시 반드시 출력
  pinMode(SWITCH_PIN, INPUT_PULLUP);
  Serial.begin(115200);
  if (bootMagic != 0xA5) { bootMagic = 0xA5; bootFails = 0; }
  // LED 배선 확인: 파랑 -> 초록 -> 빨강 순서로 잠깐씩
  digitalWrite(LED_B, HIGH); delay(250); digitalWrite(LED_B, LOW);
  digitalWrite(LED_G, HIGH); delay(250); digitalWrite(LED_G, LOW);
  digitalWrite(LED_R, HIGH); delay(250); digitalWrite(LED_R, LOW);
  mode = M_INIT; ledUpdate();
  Serial.println(F("# imu_logger_v1 시작"));
  Wire.begin(); Wire.setClock(400000);
  swOn = swRaw = (digitalRead(SWITCH_PIN) == SWITCH_ON_LEVEL);   // 켤 때 이미 내려가 있으면 그 상태로는 시작하지 않음

  sdFault = !sdBegin();
  if (sdFault) Serial.println(F("! SD 초기화 실패 (파랑 LED): 모듈 배선/카드 확인 - 계속 재시도함"));
  ledUpdate();
  delay(1500);                                           // 전원 직후 BNO08x 부팅 대기

  // 1) TCA9548A
  bool tcaOk = false;
  for (uint8_t t = 0; t < 5 && !tcaOk; t++) { tcaOk = tcaSelect(CH_BNO); if (!tcaOk) delay(300); ledUpdate(); }
  if (!tcaOk) restartAndRetry(F("TCA9548A(0x70) 응답 없음: 레벨 컨버터/전원/GND/배선 확인"));
  // 2) BNO08x 를 가장 먼저 begin (실패하면 라이브러리 상태가 남으므로 재시작으로 재시도)
  bool begun = bno08x.begin_I2C() || bno08x.begin_I2C(0x4B);
  Serial.print(F("# BNO begin_I2C: ")); Serial.println(begun ? F("성공") : F("실패"));
  if (!begun) restartAndRetry(F("BNO08x begin 실패"));
  for (uint8_t t = 0; t < 3 && !bnoOk; t++) { bnoOk = bnoEnable(); if (!bnoOk) delay(200); }
  if (!bnoOk) restartAndRetry(F("BNO08x 리포트 켜기 실패"));
  // 3) ISM330DLC 2개
  for (uint8_t i = 0; i < 2; i++) {
    for (uint8_t t = 0; t < 5 && !ismOk[i]; t++) { ismAddr[i] = 0; ismInit(i, i == 0 ? "ISM1" : "ISM2"); if (!ismOk[i]) delay(300); }
    if (!ismOk[i]) restartAndRetry(F("ISM330DLC 초기화 실패"));
  }
  // 4) 세 센서 모두 실제 데이터가 들어오는지 확인
  uint32_t t0 = millis();
  while (cnt[0] == 0 && millis() - t0 < 3000) { bnoPoll(); ledUpdate(); delay(5); }
  if (cnt[0] == 0) restartAndRetry(F("BNO08x 데이터가 안 들어옴"));
  for (uint8_t i = 0; i < 2; i++) {
    t0 = millis();
    while (cnt[i + 1] == 0 && millis() - t0 < 1000) { ismPoll(i); ledUpdate(); delay(2); }
    if (cnt[i + 1] == 0) restartAndRetry(F("ISM330DLC 데이터가 안 들어옴"));
  }
  bootFails = 0;
  mode = M_IDLE;
  Serial.println(F("# ALL OK: 센서 3개 준비됨. 스위치를 내리면 시작"));
}

void loop() {
  uint32_t now = millis();
  ledUpdate();
  printStatus(now);

  // ---- 시리얼 명령 ----
  while (Serial.available()) {
    char c = Serial.read();
    if (c >= '0' && c <= '5') { label = c - '0'; Serial.print(F("# label ")); Serial.println(label); }
    else if (c == 'r') runReq = true;
    else if (c == 'x') runReq = false;
  }

  // ---- 스위치: 30 ms 이상 안정된 변화만 인식 ----
  bool raw = (digitalRead(SWITCH_PIN) == SWITCH_ON_LEVEL);
  if (raw != swRaw) { swRaw = raw; swChangeMs = now; }
  if (swRaw != swOn && now - swChangeMs >= 30) { swOn = swRaw; runReq = swOn; }

  // ---- 종료 요청 ----
  if (!runReq) {
    if (errCode) { Serial.println(F("# 오류 상태에서 종료 요청 -> 장치 재시작")); Serial.flush(); delay(50); resetFunc(); }
    if (mode == M_REC) stopRecording();
    if (mode == M_CAL) { calAcc = false; mode = M_IDLE; }
  }

  pollAll();

  now = millis();  // 센서 데이터 수신 후 현재 시간 다시 갱신

  // ---- SD 불량이면 대기 중에 1초마다 재시도 ----
  static uint32_t lastSdTry = 0;
  if (sdFault && mode == M_IDLE && now - lastSdTry >= 1000) {
    lastSdTry = now;
    if (sdBegin()) { sdFault = false; Serial.println(F("# SD 복구됨")); }
  }

  // ---- 센서 연결 끊김 감시 ----
  if (!errCode && mode != M_CAL) {
    for (uint8_t i = 0; i < 3; i++) if (now - lastMs[i] > STALE_MS) { errCode = i + 1; break; }
    if (errCode) {
      Serial.print(F("! 센서 데이터 끊김 err=")); Serial.println(errCode);
      if (mode == M_REC) stopRecording();
    }
  }

  // ---- 시작 요청 ----
  if (runReq && mode == M_IDLE && !errCode) {
    if (sdFault && sdBegin()) sdFault = false;
    if (sdFault) { runReq = false; Serial.println(F("! SD 불량이라 시작 안 함")); }
    else startCalibration();
  }

  // ---- 캘리브레이션 ----
  if (mode == M_CAL) {
    if (!allFresh(now)) {                                // 센서 3개가 모두 연결·수신될 때까지 대기 (2초 측정은 그 뒤부터)
      calReadyMs = 0; calWinMs = 0;
      for (uint8_t i = 0; i < 2; i++) { calN[i] = 0; for (uint8_t k = 0; k < 3; k++) calSum[i][k] = 0; }
      if (now - calStartMs > CAL_NOSENSOR_MS) { errCode = 1; for (uint8_t i = 0; i < 3; i++) if (now - lastMs[i] > STALE_MS) { errCode = i + 1; break; } calAcc = false; mode = M_IDLE; Serial.println(F("! 캘리브레이션 중 센서 연결 안 됨")); }
      return;
    }
    if (!calReadyMs) { calReadyMs = now; calWinMs = now; calMoved = false; for (uint8_t i = 0; i < 2; i++) { calN[i] = 0; for (uint8_t k = 0; k < 3; k++) calSum[i][k] = 0; } }
    if (calMoved) {                                      // 움직임 감지: 2초를 처음부터 다시
      calMoved = false; calWinMs = now;
      for (uint8_t i = 0; i < 2; i++) { calN[i] = 0; for (uint8_t k = 0; k < 3; k++) calSum[i][k] = 0; }
    }
    if (now - calWinMs >= CAL_MS && calN[0] >= CAL_MIN_SAMPLES && calN[1] >= CAL_MIN_SAMPLES) {
      for (uint8_t i = 0; i < 2; i++) for (uint8_t k = 0; k < 3; k++) gyroBias[i][k] = calSum[i][k] / calN[i];
      biasApplied = true; startRecording();
    } else if (now - calReadyMs > CAL_GIVEUP_MS) {
      for (uint8_t i = 0; i < 2; i++) for (uint8_t k = 0; k < 3; k++) gyroBias[i][k] = 0;
      biasApplied = false; startRecording();
    }
    return;
  }

  // ---- 녹화: 고정 간격마다 최신 값 기록 ----
  if (mode == M_REC && now >= nextTick) {
    uint32_t tickMs = nextTick; nextTick += TICK_MS;
    if ((int32_t)(now - nextTick) > 100) nextTick = now + TICK_MS;   // 많이 밀렸으면 따라잡지 않고 다시 맞춤
    writeRow(tickMs);
    if (mode == M_REC && now - lastFlush >= FLUSH_MS) { logFile.flush(); lastFlush = now; }
  }
}
