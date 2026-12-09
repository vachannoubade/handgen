
from typing import Literal

from pydantic import BaseModel, Field


class SensorPacket(BaseModel):
    protocol_version: Literal["1.0"]

    timestamp_ms: int = Field(ge=0)
    sequence: int = Field(ge=0)

    # Five raw flex sensor readings
    flex_adc: list[int] = Field(min_length=5, max_length=5)

    # Six raw MPU6050 readings
    mpu6050_raw: list[int] = Field(min_length=6, max_length=6)


class SensorWindow(BaseModel):
    # One window contains exactly 100 packets (2 seconds at 50 Hz)
    packets: list[SensorPacket] = Field(
        min_length=100,
        max_length=100
    )
