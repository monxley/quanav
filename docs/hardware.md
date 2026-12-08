# Hardware path: ArduPilot / PX4 + Raspberry Pi companion

Quanav today works **offline** on logs. The intended setup for experiments:

```
[flight controller: ArduPilot or PX4] --DroneCAN--> [RM3100 external magnetometer]
            |  logs (.bin / .ulg)
            v
[Raspberry Pi companion computer] -- quanav log-summary / future live MAVLink reader
```

## 1. Log the right messages

- **ArduPilot:** `IMU` (TimeUS, I, GyrX..Z in rad/s, AccX..Z in m/s²) and `MAG` (MagX..Z in
  milligauss) are in the default DataFlash log. Quanav reads instance 0 of each by default.
- **PX4:** `sensor_combined` (`gyro_rad[3]`, `accelerometer_m_s2[3]`) and
  `vehicle_magnetometer` (`magnetometer_ga[3]`, gauss) are in the default ULog.

Field names were checked against ArduPilot `libraries/AP_InertialSensor/LogStructure.h`,
`libraries/AP_Compass/LogStructure.h` and PX4 `msg/SensorCombined.msg`, `msg/VehicleMagnetometer.msg`.

## 2. RM3100 over DroneCAN

From the Holybro setup guide (<https://docs.holybro.com/peripherals/rm3100-compass-dronecan/rm3100-setup-guide>):

- ArduPilot: `CAN_D1_PROTOCOL = 1`, `CAN_P1_DRIVER = 1` (or D2/P2 for CAN2), set the DroneCAN
  compass to priority 1, reboot, calibrate.
- PX4: recent firmware auto-detects it; otherwise `UAVCAN_ENABLE` = sensors automatic config and
  `UAVCAN_SUB_MAG = 1`, then calibrate.

Mount the magnetometer away from motors, ESCs, batteries and power wiring.

## 3. Characterise your sensors

Record a few minutes with the vehicle **static** and powered as in flight, then:

```bash
pip install -e ".[logs]"
quanav log-summary 00000042.BIN --fit
```

The `--fit` output gives rough white-noise densities (std·√Δt). Use an Allan-variance tool for
bias instability before putting numbers into an `IMUSpec`.

## 4. Companion computer

Any Linux SBC that runs Python 3.11+ works. Live streaming over MAVLink (`RAW_IMU`,
`SCALED_IMU`, `HIGHRES_IMU`) is on the roadmap; contributions welcome.
