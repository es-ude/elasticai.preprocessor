from pathlib import Path


def translate_path_to_int(path: Path) -> int:
    """Encoding a path as integer for passing it to a Verilog string parameter"""
    path_new = path.as_posix().encode("ascii")
    return int.from_bytes(path_new, byteorder="big") | (ord("/") << (len(path_new) * 8))


def write_mem_file(path: Path, data: list[int], bitwidth: int) -> None:
    hex_digits = (bitwidth + 3) // 4
    mask = (1 << bitwidth) - 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.as_posix(), "w") as f:
        for value in data:
            f.write(f"{value & mask:0{hex_digits}x}\n")  # two's complement
