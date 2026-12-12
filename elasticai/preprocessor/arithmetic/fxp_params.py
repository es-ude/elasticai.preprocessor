from dataclasses import dataclass


@dataclass(frozen=True)
class FxpParams:
    total_bits: int
    frac_bits: int
    signed: bool = True

    def __post_init__(self):
        if self.total_bits <= 0:
            raise Exception(
                f"total bits need to be > 0 for {self.__class__.__name__}. "
                f"You have set {self.total_bits=}."
            )
        if self.frac_bits > self.total_bits:
            raise Exception(
                f"total bits-1 needs to be > frac bits for {self.__class__.__name__}. "
                f"You have set {self.total_bits=} and {self.frac_bits=}."
            )

    @property
    def minimum_as_integer(self) -> int:
        return 2 ** (self.total_bits - 1) * (-1) if self.signed else 0

    @property
    def maximum_as_integer(self) -> int:
        return 2 ** (self.total_bits - 1) - 1 if self.signed else 2**self.total_bits - 1

    @property
    def minimum_as_rational(self) -> float:
        return self.minimum_as_integer * self.minimum_step_as_rational

    @property
    def minimum_step_as_rational(self) -> float:
        return 1 / (1 << self.frac_bits)

    @property
    def maximum_as_rational(self) -> float:
        return self.maximum_as_integer * self.minimum_step_as_rational

    def integer_out_overflow(self, number: int) -> bool:
        return number > self.maximum_as_integer

    def integer_out_underflow(self, number: int) -> bool:
        return number < self.minimum_as_integer

    def integer_out_of_bounds(self, number: int) -> bool:
        return self.integer_out_underflow(number) or self.integer_out_overflow(number)

    def rational_out_overflow(self, number: float) -> bool:
        return number > self.maximum_as_rational

    def rational_out_underflow(self, number: float) -> bool:
        return number < self.minimum_as_rational

    def rational_out_of_bounds(self, number: float) -> bool:
        return self.rational_out_underflow(number) or self.rational_out_overflow(number)
