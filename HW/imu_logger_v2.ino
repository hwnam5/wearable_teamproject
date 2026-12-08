// imu_logger_v2 : (v1 대비: 캘리브레이션 단계 삭제 -> 시작 즉시 녹화, 처음 2초는 정지 구간(초록), time_ms 를 실제 기록 시각으로 수정)
//   학습 데이터 수집용 (라벨 있음).  9축 BNO08x 1개 + 6축 ISM330DLC 2개 -> SD 카드.
//   라벨(동작 번호)은 PC 의 파이썬 UI(imu_label_gui_v2.py) 버튼으로 바꾸고, 데이터는 아두이노가 SD 에 직접 저장한다.
//
// 동작 순서:  전원 ON -> (센서 3개 준비될 때까지 초록 LED) -> 대기(LED 꺼짐)
//             스위치 ON(내림) 또는 UI 의 START -> 바로 녹화 시작: 처음 2초는 초록(가만히 서 있기, 이 구간도 기록됨) -> 그 뒤 빨강(본 동작)
//             -> 스위치 OFF(올림) 또는 UI 의 STOP -> 파일 닫기(저장) -> 대기
//   전원을 켤 때 스위치가 이미 내려가 있으면 시작하지 않음 (한 번 올렸다가 내려야 시작)
// LED:  빨강 상시 = 녹화(본 동작) | 초록 = 녹화 시작 후 처음 2초(정지 구간) 및 전원 직후 센서 준비 | 파랑 = SD 카드 불량
//       빨강 빠른 깜빡임(0.1초) = 그 밖의 예상치 못한 오류 (센서 연결 끊김/초기화 실패 등).  스위치를 올리면 장치가 다시 시작됨
// 시리얼(115200) 명령:  0~5 = 라벨 (0 IDLE, 1 CW turn walk, 2 CCW turn walk, 3 Stairs up, 4 Stairs down, 5 Sit-to-stand)
//                       r = 시작(스위치 내림과 같음), x = 종료(스위치 올림과 같음)
// 시리얼 출력: 1초마다 'S,mode,label,switch,bnoHz,ism1Hz,ism2Hz,sdOk,rows,file,err,loopMaxMs'   mode: 0 초기화 1 대기 2 녹화 중 정지 구간(처음 2초) 3 녹화(본 동작)
//              그 밖의 '#' 줄은 안내, '!' 줄은 오류
// 파일: TRN0001.CSV, TRN0002.CSV ...  (녹화 시작마다 새 파일).  '#' 로 시작하는 줄은 설명: pd.read_csv(file, comment='#')
// CSV 컬럼(23열): time_ms(녹화 시작 후), BNO acc_xyz(g) gyro_xyz(dps) mag_xyz(uT), ISM1 acc_xyz gyro_xyz, ISM2 acc_xyz gyro_xyz, label
//   time_ms = 그 줄을 실제로 기록한 시각(녹화 시작 후 ms). 목표 간격 20 ms(50 Hz)지만 loop() 가 느리면 간격이 그만큼 벌어짐(시각은 정확).
//   처음 STILL_MS(2000 ms) 동안은 가만히 서 있는 구간 (자이로 영점은 분석 쪽에서 이 구간 평균으로 계산). 센서 값은 보정 없는 원래 값.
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
const uint16_t STILL_MS = 2000;                       // 녹화 시작 후 이 시간 동안 초록 LED (가만히 서 있는 구간, 기록은 됨)
const uint16_t STALE_MS = 1000;                       // 센서 데이터가 이 시간 동안 없으면 "연결 끊김" 오류
const uint16_t FLUSH_MS = 1000;
const float    G_MS2 = 9.80665f;

// ---------- 상태 ----------
enum Mode : uint8_t { M_INIT = 0, M_IDLE = 1, M_REC = 3 };   // 2 는 상태 출력에서 '녹화 중 정지 구간' 표시용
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
uint32_t recStartMs = 0;
uint32_t loopMax = 0;         // 1초 동안 가장 길었던 loop() 한 바퀴 시간 (ms, 상태 표시용)

// ---------- LED ----------
void ledUpdate() {
  uint32_t t = millis();
  bool r = false, g = false, b = false;
  if (errCode) r = ((t / 100) & 1);
  else if (sdFault) b = true;
  else if (mode == M_INIT) g = true;
  else if (mode == M_REC) { if (t - recStartMs < STILL_MS) g = true; else r = true; }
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
uint32_t lastFlush = 0, nextTick = 0, rows = 0;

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

void startRecording() {
  for (uint16_t n = 1; n < 10000; n++) {
    sprintf(fileName, "TRN%04u.CSV", n);
    if (!SD.exists(fileName)) break;
  }
  logFile = SD.open(fileName, FILE_WRITE);
  if (!logFile) { sdFault = true; mode = M_IDLE; runReq = false; Serial.println(F("! SD 파일 열기 실패")); return; }
  logFile.println(F("# imu_logger_v2  labeled  target 50Hz sample-and-hold  units: acc g, gyro dps, mag uT"));
  logFile.println(F("# time_ms = 실제 기록 시각(녹화 시작 후 ms). 처음 2000 ms 는 정지 구간(초록 LED). 센서 값은 보정 없는 원래 값"));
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

void writeRow(uint32_t tMs) {
  char buf[260]; char *p = buf;
  p += sprintf(p, "%lu", (unsigned long)(tMs - recStartMs));
  for (uint8_t i = 0; i < 9; i++) { *p++ = ','; p = putF(p, bv[i], i < 3 ? 3 : (i < 6 ? 2 : 1)); }
  for (uint8_t s = 0; s < 2; s++)
    for (uint8_t i = 0; i < 6; i++) {
      *p++ = ',';
      p = putF(p, ismV[s][i], i < 3 ? 3 : 2);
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
  Serial.print(F("S,")); Serial.print((mode == M_REC && now - recStartMs < STILL_MS) ? 2 : (uint8_t)mode); Serial.print(','); Serial.print(label); Serial.print(','); Serial.print(swOn); Serial.print(',');
  Serial.print(hzCnt[0]); Serial.print(','); Serial.print(hzCnt[1]); Serial.print(','); Serial.print(hzCnt[2]); Serial.print(',');
  Serial.print(!sdFault); Serial.print(','); Serial.print(rows); Serial.print(','); Serial.print(mode == M_REC ? fileName : "-"); Serial.print(',');
  Serial.print(errCode); Serial.print(','); Serial.println(loopMax);
  hzCnt[0] = hzCnt[1] = hzCnt[2] = 0; loopMax = 0;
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
  Serial.println(F("# imu_logger_v2 시작"));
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
  Serial.println(F("# ALL OK: 센서 3개 준비됨. 스위치를 내리면 바로 녹화 시작 (처음 2초 초록 = 가만히)"));
}

void loop() {
  static uint32_t lastLoopMs = 0;
  uint32_t now = millis();
  if (lastLoopMs && now - lastLoopMs > loopMax) loopMax = now - lastLoopMs;
  lastLoopMs = now;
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
  if (!errCode) {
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
    else startRecording();                             // 캘리브레이션 단계 없이 바로 녹화 (처음 2초는 LED 초록)
  }

  // ---- 녹화: 목표 간격(TICK_MS)마다 최신 값을 기록. 시각은 예정 시각이 아니라 실제 시각(now) ----
  //  v1 버그: 예정 시각(nextTick)을 기록해서, loop() 가 20 ms 보다 느리면 줄 간격이 20 ms 로 적힌 채 오차가 쌓이다가
  //           100 ms 를 넘으면 한 번에 건너뛰어 '빠진 구간'처럼 보였음 (실제로는 빠진 줄 없이 약 45 ms 간격)
  if (mode == M_REC && (int32_t)(now - nextTick) >= 0) {
    nextTick += TICK_MS;
    if ((int32_t)(now - nextTick) >= 0) nextTick = now + TICK_MS;   // 밀렸으면 따라잡지 않음 (한 번에 여러 줄을 쓰지 않음)
    writeRow(now);
    if (mode == M_REC && now - lastFlush >= FLUSH_MS) { logFile.flush(); lastFlush = now; }
  }
}
