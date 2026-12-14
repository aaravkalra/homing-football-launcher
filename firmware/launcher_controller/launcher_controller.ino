/*
  Homing Football Launcher — Arduino Uno motor controller
  ------------------------------------------------------
  The laptop (Python + OpenCV) decides WHERE and HOW HARD to throw and sends simple text
  commands over USB. This sketch turns them into motor signals:
    - 2x BTS7960 drivers  -> 2x 775 DC motors (throwing wheels), PWM
    - A4988 driver         -> NEMA 17 stepper (pan / left-right aim), STEP + DIR pulses
    - MG996R servo         -> ball feeder
    - Start button         -> tells the laptop to throw

  WIRING (Uno pin -> part)
    D2  -> A4988 STEP                D5  -> BTS7960 #1 (left wheel)  RPWM
    D4  -> A4988 DIR                 D6  -> BTS7960 #2 (right wheel) RPWM
    D12 -> A4988 EN (LOW = on)       D7  -> BTS7960 #1 R_EN + L_EN (tie together)
    D9  -> MG996R signal (orange)    D8  -> BTS7960 #2 R_EN + L_EN (tie together)
    A0  -> Start button -> GND       BTS7960 LPWM pins -> GND (wheels only spin one way;
    D13 -> LED (on = wheels spinning)    if a wheel spins backwards, swap its motor wires)
    A4988: MS1 + MS2 -> 5V (1/8 step, matches config.yaml microsteps: 8), RESET -> SLEEP,
           VMOT -> 12V with a 100uF cap, set the current limit pot before connecting the motor!
    MG996R: power from a separate 5-6V supply (NOT the Uno 5V pin), share GND with the Uno.
    BTS7960 VCC -> Uno 5V, GND -> Uno GND. All grounds connected together.
    E-STOP: the physical e-stop must cut the 12V motor power. Software is not a safety system.

  SERIAL PROTOCOL (115200 baud, one command per line) — see launcher/hardware.py
    W <l> <r>   wheel PWM 0-255         P <steps>  pan target (absolute)
    Z           current pan = 0         F          fire (push ball)
    S           stop everything         L <steps>  pan limit (+/-)
    V <sp> <ac> stepper steps/s, steps/s^2          E <0|1> stepper enable
    H           heartbeat               ?          prints READY
  Sends: "READY launcher v1", "S pos target wl wr feed" (10 Hz), "FIRED", "BTN START", "WDT", "ERR ..."

  WATCHDOG: if no command arrives for 600 ms (laptop crashed / cable pulled), wheels stop.
*/
#include <Servo.h>

const uint8_t PIN_STEP        = 2;
const uint8_t PIN_DIR         = 4;
const uint8_t PIN_STEPPER_EN  = 12;
const uint8_t PIN_WHEEL_PWM[2] = {5, 6};
const uint8_t PIN_WHEEL_EN[2]  = {7, 8};
const uint8_t PIN_FEED_SERVO  = 9;
const uint8_t PIN_START_BTN   = A0;
const uint8_t PIN_LED         = 13;

const int FEED_REST_DEG = 15;
const int FEED_PUSH_DEG = 105;
const unsigned long FEED_PUSH_MS   = 300;
const unsigned long FEED_RETURN_MS = 350;
const int MIN_FIRE_PWM = 40;
const unsigned long WATCHDOG_MS = 600;
const unsigned long STATUS_MS   = 100;
const unsigned long RAMP_MS     = 5;
const int RAMP_UP   = 3;
const int RAMP_DOWN = 6;

float stepMaxSpeed = 1600.0;
float stepAccel    = 6400.0;
long  panLimit     = 1600;

Servo feedServo;
long panPos = 0, panTarget = 0;
float stepSpeed = 0.0;
unsigned long lastStepUs = 0, lastVelUs = 0;
bool stepperEnabled = false;

int wheelTarget[2] = {0, 0};
int wheelPwm[2] = {0, 0};
unsigned long lastRampMs = 0;

enum FeedState { FEED_IDLE, FEED_PUSHING, FEED_RETURNING };
FeedState feedState = FEED_IDLE;
unsigned long feedT0 = 0;

unsigned long lastCmdMs = 0, lastStatusMs = 0;
bool wdtTripped = false;

bool btnLast = HIGH;
unsigned long btnChangeMs = 0;
bool btnStable = HIGH;

char buf[48];
uint8_t blen = 0;

void setStepperEnabled(bool on) {
  stepperEnabled = on;
  digitalWrite(PIN_STEPPER_EN, on ? LOW : HIGH);
}

void stopAll() {
  wheelTarget[0] = wheelTarget[1] = 0;
  panTarget = panPos;
}

void startFeed() {
  if (feedState != FEED_IDLE) { Serial.println(F("ERR feed busy")); return; }
  if (wheelPwm[0] < MIN_FIRE_PWM || wheelPwm[1] < MIN_FIRE_PWM) {
    Serial.println(F("ERR wheels not spinning")); return;
  }
  feedServo.write(FEED_PUSH_DEG);
  feedState = FEED_PUSHING;
  feedT0 = millis();
  Serial.println(F("FIRED"));
}

void handleCommand(char *s) {
  lastCmdMs = millis();
  wdtTripped = false;
  char *p = s + 1;
  switch (s[0]) {
    case 'W': {
      long l = strtol(p, &p, 10);
      long r = strtol(p, &p, 10);
      wheelTarget[0] = constrain(l, 0, 255);
      wheelTarget[1] = constrain(r, 0, 255);
      break;
    }
    case 'P': {
      long t = strtol(p, &p, 10);
      panTarget = constrain(t, -panLimit, panLimit);
      if (!stepperEnabled) setStepperEnabled(true);
      break;
    }
    case 'Z': panPos = 0; panTarget = 0; stepSpeed = 0; break;
    case 'F': startFeed(); break;
    case 'S': stopAll(); Serial.println(F("OK S")); break;
    case 'L': panLimit = labs(strtol(p, &p, 10)); break;
    case 'V': {
      long sp = strtol(p, &p, 10);
      long ac = strtol(p, &p, 10);
      if (sp > 0) stepMaxSpeed = sp;
      if (ac > 0) stepAccel = ac;
      break;
    }
    case 'E': setStepperEnabled(strtol(p, &p, 10) != 0); break;
    case 'H': break;
    case '?': Serial.println(F("READY launcher v1")); break;
    default:
      Serial.print(F("ERR unknown "));
      Serial.println(s);
  }
}

void readSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (blen) { buf[blen] = 0; handleCommand(buf); blen = 0; }
    } else if (blen < sizeof(buf) - 1) {
      buf[blen++] = c;
    } else {
      blen = 0;
    }
  }
}

void runStepper() {
  unsigned long now = micros();
  if (now - lastVelUs >= 1000) {
    float dt = (now - lastVelUs) * 1e-6;
    lastVelUs = now;
    long dist = panTarget - panPos;
    float stopDist = stepSpeed * stepSpeed / (2.0 * stepAccel);
    bool sameDir = (dist > 0 && stepSpeed >= 0) || (dist < 0 && stepSpeed <= 0);
    if (dist == 0 && fabs(stepSpeed) <= stepAccel * dt * 2) {
      stepSpeed = 0;
    } else if (!sameDir || labs(dist) <= stopDist) {
      float dv = min(fabs(stepSpeed), stepAccel * dt);
      stepSpeed -= (stepSpeed > 0 ? dv : -dv);
    } else {
      stepSpeed += (dist > 0 ? 1 : -1) * stepAccel * dt;
      stepSpeed = constrain(stepSpeed, -stepMaxSpeed, stepMaxSpeed);
    }
  }
  if (stepSpeed != 0 && stepperEnabled) {
    unsigned long interval = (unsigned long)(1e6 / fabs(stepSpeed));
    if (now - lastStepUs >= interval) {
      lastStepUs = now;
      bool fwd = stepSpeed > 0;
      digitalWrite(PIN_DIR, fwd ? HIGH : LOW);
      digitalWrite(PIN_STEP, HIGH);
      delayMicroseconds(2);
      digitalWrite(PIN_STEP, LOW);
      panPos += fwd ? 1 : -1;
    }
  }
}

void runWheels() {
  unsigned long now = millis();
  if (now - lastRampMs < RAMP_MS) return;
  lastRampMs = now;
  for (uint8_t i = 0; i < 2; i++) {
    int d = wheelTarget[i] - wheelPwm[i];
    if (d > 0) wheelPwm[i] += min(d, RAMP_UP);
    else if (d < 0) wheelPwm[i] -= min(-d, RAMP_DOWN);
    digitalWrite(PIN_WHEEL_EN[i], (wheelPwm[i] > 0 || wheelTarget[i] > 0) ? HIGH : LOW);
    analogWrite(PIN_WHEEL_PWM[i], wheelPwm[i]);
  }
  digitalWrite(PIN_LED, (wheelPwm[0] > 0 || wheelPwm[1] > 0) ? HIGH : LOW);
}

void runFeed() {
  unsigned long el = millis() - feedT0;
  if (feedState == FEED_PUSHING && el >= FEED_PUSH_MS) {
    feedServo.write(FEED_REST_DEG);
    feedState = FEED_RETURNING;
    feedT0 = millis();
  } else if (feedState == FEED_RETURNING && el >= FEED_RETURN_MS) {
    feedState = FEED_IDLE;
  }
}

void runButton() {
  bool b = digitalRead(PIN_START_BTN);
  if (b != btnLast) { btnLast = b; btnChangeMs = millis(); }
  if (millis() - btnChangeMs > 30 && b != btnStable) {
    btnStable = b;
    if (btnStable == LOW) Serial.println(F("BTN START"));
  }
}

void runWatchdog() {
  if (!wdtTripped && millis() - lastCmdMs > WATCHDOG_MS) {
    wheelTarget[0] = wheelTarget[1] = 0;
    wdtTripped = true;
    Serial.println(F("WDT"));
  }
}

void sendStatus() {
  if (millis() - lastStatusMs < STATUS_MS) return;
  lastStatusMs = millis();
  Serial.print(F("S "));
  Serial.print(panPos); Serial.print(' ');
  Serial.print(panTarget); Serial.print(' ');
  Serial.print(wheelPwm[0]); Serial.print(' ');
  Serial.print(wheelPwm[1]); Serial.print(' ');
  Serial.println(feedState == FEED_IDLE ? 0 : 1);
}

void setup() {
  pinMode(PIN_STEP, OUTPUT);
  pinMode(PIN_DIR, OUTPUT);
  pinMode(PIN_STEPPER_EN, OUTPUT);
  setStepperEnabled(false);
  for (uint8_t i = 0; i < 2; i++) {
    pinMode(PIN_WHEEL_PWM[i], OUTPUT);
    pinMode(PIN_WHEEL_EN[i], OUTPUT);
    analogWrite(PIN_WHEEL_PWM[i], 0);
    digitalWrite(PIN_WHEEL_EN[i], LOW);
  }
  pinMode(PIN_START_BTN, INPUT_PULLUP);
  pinMode(PIN_LED, OUTPUT);
  feedServo.attach(PIN_FEED_SERVO);
  feedServo.write(FEED_REST_DEG);
  Serial.begin(115200);
  lastCmdMs = millis();
  wdtTripped = true;
  Serial.println(F("READY launcher v1"));
}

void loop() {
  readSerial();
  runWatchdog();
  runStepper();
  runWheels();
  runFeed();
  runButton();
  sendStatus();
}
