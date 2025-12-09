# DCompute Scan

This project implements parallel prefix sum (scan) using DCompute and compares it with CUB equivalents.

## Installation

Follow the instructions for installing DCompute in the official DCompute [repo](https://github.com/libmir/dcompute/tree/master).

## Usage

Use dub build and the provided dub.json. You should have the LDC compiler installed following the DCompute installation steps, which must be passed at this step.
```bash
dub build --compiler=./ldc2
```

## Code Structure
Source code can be found in `src`. The file `mykernel.d` contains all the kernel code for block and device scan and necessary helper kernels. File `launch_kernels.d` contains code to launch these kernels using the DCompute API. File `main.d` is the entry point, and calls the launch code for different strategies of scan depending on input arguments. File `shared_config.d` contains struct definitions.

The `cub_kernels` directory contains block scan and device scan code written using NVIDIA's CUB library, and can be used to benchmark performance.
