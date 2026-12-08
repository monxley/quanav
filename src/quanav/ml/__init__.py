"""Passive ML estimation of air velocity and wind from multicopter dynamics (ground-side research benchmark).

No camera, lidar, radar or GNSS: IMU specific force and rates, attitude, thrust command, rotor speed and motor
current, barometer. Synthetic flights only (``flight``), windowed features (``features``), estimators (``models``,
``qnn``) and the 36 km out-and-back dead-reckoning benchmark (``bench``). See ``docs/ml-wind.md``.
"""

DISCLAIMER = (
    "Synthetic benchmark. Nothing here was measured on a real vehicle; the quantum model is a classical simulation "
    "trained on the ground and no quantum advantage is claimed."
)

__all__ = ["DISCLAIMER"]
