#define LED_BUILTIN 2

#define SENSOR1 27  // Inlet flow sensor
#define SENSOR2 26  // Outlet flow sensor

// Calibration factors (pulses per litre/minute)
float calibrationFactor1 = 4.5;
float calibrationFactor2 = 4.5;

// Timing
unsigned long currentMillis = 0;
unsigned long previousMillis = 0;
const unsigned long interval = 1000;

// 4-second rolling pulse buffer to eliminate +-13.33 L/min single-pulse quantization jitter
const int SMOOTH_N = 4;
unsigned long pulseBuf1[SMOOTH_N] = {0, 0, 0, 0};
unsigned long pulseBuf2[SMOOTH_N] = {0, 0, 0, 0};
unsigned long timeBuf[SMOOTH_N]   = {1000, 1000, 1000, 1000};
int bufIdx = 0;
int bufCount = 0;

// Pulse counters
volatile unsigned long pulseCount1 = 0;
volatile unsigned long pulseCount2 = 0;

// Flow calculations
float flowRate1 = 0.0;
float flowRate2 = 0.0;

float flowMilliLitres1 = 0;
float flowMilliLitres2 = 0;

float totalMilliLitres1 = 0;
float totalMilliLitres2 = 0;

// Leakage detection
float leakageThreshold = 10.0; // Percentage
float flowDifference = 0.0;
bool leakageDetected = false;

// Interrupt functions
void IRAM_ATTR pulseCounter1()
{
  pulseCount1++;
}

void IRAM_ATTR pulseCounter2()
{
  pulseCount2++;
}

void setup()
{
  Serial.begin(115200);

  pinMode(LED_BUILTIN, OUTPUT);

  pinMode(SENSOR1, INPUT_PULLUP);
  pinMode(SENSOR2, INPUT_PULLUP);

  attachInterrupt(
    digitalPinToInterrupt(SENSOR1),
    pulseCounter1,
    FALLING
  );

  attachInterrupt(
    digitalPinToInterrupt(SENSOR2),
    pulseCounter2,
    FALLING
  );

  previousMillis = millis();

  Serial.println("Water Leakage Detection System Started");
}

void loop()
{
  currentMillis = millis();

  if (currentMillis - previousMillis >= interval)
  {
    unsigned long elapsedTime =
      currentMillis - previousMillis;

    previousMillis = currentMillis;

    // Safely read and reset pulse counters
    noInterrupts();

    unsigned long pulses1 = pulseCount1;
    unsigned long pulses2 = pulseCount2;

    pulseCount1 = 0;
    pulseCount2 = 0;

    interrupts();

    // Reset rolling buffer cleanly when pump stops (both sensors 0 pulses)
    if (pulses1 == 0 && pulses2 == 0)
    {
      bufCount = 0;
      bufIdx = 0;
    }

    unsigned long sumPulses1 = 0;
    unsigned long sumPulses2 = 0;
    unsigned long sumTimeMs  = 0;

    if (pulses1 == 0 && pulses2 == 0)
    {
      flowRate1 = 0.0;
      flowRate2 = 0.0;
    }
    else
    {
      pulseBuf1[bufIdx] = pulses1;
      pulseBuf2[bufIdx] = pulses2;
      timeBuf[bufIdx]   = elapsedTime;
      bufIdx = (bufIdx + 1) % SMOOTH_N;
      if (bufCount < SMOOTH_N) bufCount++;

      for (int i = 0; i < bufCount; i++)
      {
        sumPulses1 += pulseBuf1[i];
        sumPulses2 += pulseBuf2[i];
        sumTimeMs  += timeBuf[i];
      }

      flowRate1 =
        (sumPulses1 * 60000.0) /
        (calibrationFactor1 * sumTimeMs);

      flowRate2 =
        (sumPulses2 * 60000.0) /
        (calibrationFactor2 * sumTimeMs);
    }

    // Calculate water volume in mL
    flowMilliLitres1 =
      (flowRate1 * elapsedTime) / 60.0;

    flowMilliLitres2 =
      (flowRate2 * elapsedTime) / 60.0;

    // Accumulate total water volume
    totalMilliLitres1 += flowMilliLitres1;
    totalMilliLitres2 += flowMilliLitres2;

    // Calculate flow difference
    if (flowRate1 > 0.1)
    {
      flowDifference =
        ((flowRate1 - flowRate2) / flowRate1) * 100.0;
    }
    else
    {
      flowDifference = 0;
    }

    // Leakage detection
    if (flowDifference > leakageThreshold &&
        flowRate1 > 0.1)
    {
      leakageDetected = true;
    }
    else
    {
      leakageDetected = false;
    }

    // LED indication
    digitalWrite(LED_BUILTIN, leakageDetected ? HIGH : LOW);

    // Serial monitor output
    Serial.println("--------------------------------");

    Serial.print("Inlet Flow Rate: ");
    Serial.print(flowRate1, 2);
    Serial.println(" L/min");

    Serial.print("Outlet Flow Rate: ");
    Serial.print(flowRate2, 2);
    Serial.println(" L/min");

    Serial.print("Inlet Total Volume: ");
    Serial.print(totalMilliLitres1 / 1000.0, 3);
    Serial.println(" L");

    Serial.print("Outlet Total Volume: ");
    Serial.print(totalMilliLitres2 / 1000.0, 3);
    Serial.println(" L");

    Serial.print("Flow Difference: ");
    Serial.print(flowDifference, 2);
    Serial.println(" %");

    if (leakageDetected)
    {
      Serial.println("WARNING: POSSIBLE WATER LEAKAGE DETECTED!");
    }
    else
    {
      Serial.println("STATUS: NO LEAKAGE DETECTED");
    }
  }
}