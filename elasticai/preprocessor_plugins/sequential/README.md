# Sequential (plugin)

Code generators for chaining the pre-processing modules:

* `verilog/sequential.v`, `src/chain.py`: frame `SEQUENTIAL_0` which wires the Verilog modules
* `c/sequential_template.h`, `src/sequential_c.py`: C frame (still a placeholder, it does not call the modules)

The usage, the interface between the modules and the skeleton are described in
[preprocessor/sequential](../../preprocessor/sequential/README.md).
