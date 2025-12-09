// Make sure to install the opencl headers:
// e.g.
// sudo apt install opencl-headers ocl-icd-opencl-dev -y
//
//
// Compilation: dmd opencl.d -L-L/lib/x86_64-linux-gnu/ -L-lOpenCL -of=prog
// D standard includes
import launch_kernels;
import scan;
import std.conv;

int main(string[] args)
{
	string implementation = "naive";
	if (args.length > 1) {
		implementation = args[1];
	}
	int n_iter = 1;
	if (args.length > 2) {
		n_iter = to!int(args[2]);
	}
	bool print = false;
	if (args.length > 3) {
		print = true;
	}
	if (implementation == "serial") {
		enum int N = 1<<10;
		run_serial_scan!N(n_iter);
	}
	else if (implementation == "device") {
		enum int N = 1<<18;
		enum int threads_per_block = 32;
		enum int N_blocks = 256;
		run_device_scan_kernel!(float, N, N_blocks, threads_per_block)(n_iter, print);
	}
	else {
		enum int N = 1024;
		enum int block_size = 128;
		run_scan_kernel!(float, N, block_size)(implementation, n_iter);
	}
    return 0;
}

