from dataclasses import dataclass
from operator import index
from typing import overload

import numpy as np

from .fxp_params import FxpParams


@dataclass
class FxpArithmetic:
    def __init__(self, fxp_params: FxpParams):
        self._config = fxp_params

    @property
    def config(self) -> FxpParams:
        return self._config

    @property
    def total_bits(self) -> int:
        return self._config.total_bits

    @property
    def frac_bits(self) -> int:
        return self._config.frac_bits

    @property
    def minimum_as_integer(self) -> int:
        return self._config.minimum_as_integer

    @property
    def maximum_as_integer(self) -> int:
        return self._config.maximum_as_integer

    @property
    def minimum_as_rational(self) -> float:
        return self._config.minimum_as_rational

    @property
    def maximum_as_rational(self) -> float:
        return self._config.maximum_as_rational

    def integer_out_of_bounds(self, number: int) -> bool:
        return self._config.integer_out_of_bounds(number)

    def cut_as_integer(self, number: float) -> int:
        """Cut the input number to integer directly (more like in hardware)"""
        return int(number / self._config.minimum_step_as_rational)

    def cut_as_rational(self, number: float) -> float:
        """Cut the input number to the fixed point grid (more like in hardware)"""
        return float(self.cut_as_integer(number) * self._config.minimum_step_as_rational)

    def round_to_integer(self, number: float) -> int:
        """Mathematical Round function for number"""
        return round(number / self._config.minimum_step_as_rational)

    def round_to_rational(self, number: float) -> float:
        """Mathematical Round function for number"""
        return self.round_to_integer(number) * self._config.minimum_step_as_rational

    def as_rational(self, number: int) -> float:
        return number * self._config.minimum_step_as_rational

    @overload
    def clamp(self, number: int) -> int: ...

    @overload
    def clamp(self, number: float) -> float: ...

    def clamp(self, number: float) -> float:
        """Integers are limited to the integer range, floats to the rational range"""
        if isinstance(number, (int, np.integer)):
            return min(max(number, self.minimum_as_integer), self.maximum_as_integer)
        return min(max(number, self.minimum_as_rational), self.maximum_as_rational)

    @overload
    def to_twos(self, number: int) -> int: ...

    @overload
    def to_twos(self, number: float) -> float: ...

    def to_twos(self, number: float) -> float:
        """Two's complement of an integer or of a rational number on the fixed point grid"""
        mask = (1 << self.total_bits) - 1
        if isinstance(number, (int, np.integer)):
            return int(number) & mask
        return (self.round_to_integer(number) & mask) * self._config.minimum_step_as_rational

    def is_power_of_2(self, number: int) -> bool:
        value = abs(index(number))
        return value != 0 and (value & (value - 1)) == 0
