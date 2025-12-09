module launch_kernels;
import std.stdio;
import ldc.dcompute;
import std.algorithm;
import std.stdio;
import std.file;
import std.traits;
import std.meta;
import std.exception : enforce;
import std.experimental.allocator;
import std.array;
import std.datetime.stopwatch;
import std.math;
import std.math.operations;
import std.format;
import std.random;
import mykernels;
import sharedconfig;
import scan;
import dcompute.driver.cuda;

void run_serial_scan(int N)(int n_iter) {
	float[N] res, x, ans;
	float[] times;
	int seed = 42;
	auto rnd = Mt19937(seed);
	StopWatch sw;
	foreach (i; 0 .. N) {
		x[i] = 1;//uniform(0.0, 1.0, rnd);
		if (i == 0)
			ans[i] = x[i];
		else
			ans[i] = ans[i-1] + x[i];
	}
	foreach (iter; 0 .. n_iter) {
		sw.start();
		foreach (i; 0 .. N) {
			if (i == 0)
				res[i] = x[i];
			else
				res[i] = x[i] + res[i-1];
		}
		sw.stop();
		times ~= sw.peek.total!"nsecs";
		sw.reset();
		if (iter == n_iter - 1) {
			writeln("final: ", res[N - 1]);
		}
		foreach(i; 0 .. N) {
			enforce(isClose(res[i], ans[i]));
			res[i] = 0;
		}	
	}
	float mean = times.reduce!((a, b) => a + b);
	mean /= times.length;
	float ss = times.fold!((a, b) => a + (b - mean) * (b - mean))(0.0);
	float stdev = sqrt(ss / (times.length - 1));
	writeln(format("Mean Elapsed Time (nanoseconds): %.2f", mean));
	writeln(format("Stdev Elapsed Time (nanoseconds): %.2f", stdev));
	writeln(times);
}

void run_scan_kernel(T, int N, int block_size)(string impl, int n_iter) {
    T[N] res, x, ans;
	int seed = 42;
	auto rnd = Mt19937(seed);

    foreach (i; 0 .. N)
    {
        x[i] = 1;//uniform(0.0, 1.0, rnd);
		res[i] = 0;
		if (i == 0)
			ans[i] = x[i];
		else
			ans[i] = ans[i-1] + x[i];
    }

	Platform.initialise();

    auto devs = Platform.getDevices(theAllocator);
    auto dev   = devs[0];
    auto ctx   = Context(dev); scope(exit) ctx.detach();

    // Change the file to match your GPU.
    Program.globalProgram = Program.fromFile("kernels_cuda800_64.ptx");
    auto q = Queue(false);

    Buffer!(T) b_res, b_x;
    b_res =  Buffer!(T)(res[]); scope(exit) b_res.release();
    b_x   =  Buffer!(T)(x[]);   scope(exit) b_x.release();

    b_x.copy!(Copy.hostToDevice);
    b_res.copy!(Copy.hostToDevice);

	foreach(iter; 0 .. n_iter) {
		if (impl == "naive") {
			q.enqueue!(naiveBlockScan!(addOp!T, T, block_size, N))
					  ([1,1,1],[block_size,1,1],SharedBlock!(T, block_size).sizeof)
					  (b_x,b_res);
		} else if (impl == "dec") {
			q.enqueue!(decoupledBlockScan!(addOp!T, T, block_size, N))
					  ([1,1,1],[block_size,1,1],SharedBlockDec!(T, block_size).sizeof)
					  (b_x,b_res);
		} else if (impl == "single") {
			q.enqueue!(serialScan!(addOp!T, T, N))
					  ([1,1,1],[1,1,1])
					  (b_x,b_res);
		} else {
			writeln("Implementation ", impl, " not recognized! Try serial, naive, dec, single, or device");
			return;
		}
    	b_res.copy!(Copy.deviceToHost);
		if (iter == n_iter - 1)
			writeln(res);
		foreach(i; 0 .. N) {
			enforce(isClose(res[i], ans[i]));
			res[i] = 0;
		}	
    	b_res.copy!(Copy.hostToDevice);
	}
	writeln("final sum: ", res[N - 1]); 
}

void run_device_scan_kernel(T, int N, int N_blocks, int block_size)(int n_iter, bool print_res) {
    T[N] res, x, ans;
	int seed = 42;
	auto rnd = Mt19937(seed);

    foreach (i; 0 .. N)
    {
        x[i] = 1;//uniform(0.0, 1.0, rnd);
		res[i] = 0;
		if (i == 0)
			ans[i] = x[i];
		else
			ans[i] = ans[i-1] + x[i];
    }

	Platform.initialise();

    auto devs = Platform.getDevices(theAllocator);
    auto dev   = devs[0];
    auto ctx   = Context(dev); scope(exit) ctx.detach();

    // Change the file to match your GPU.
    Program.globalProgram = Program.fromFile("kernels_cuda800_64.ptx");
    auto q = Queue(false);

    Buffer!(T) b_res, b_x;
    b_res =  Buffer!(T)(res[]); scope(exit) b_res.release();
    b_x   =  Buffer!(T)(x[]);   scope(exit) b_x.release();

    b_x.copy!(Copy.hostToDevice);
    b_res.copy!(Copy.hostToDevice);

	foreach(iter; 0 .. n_iter) {
		alias SB = SharedBlockDec!(T, N_blocks); // scan tile state descriptor for each block
		SB[1] stsArr = [SB.init];
		Buffer!SB b_sts = Buffer!(SB)(stsArr[]); scope(exit) b_sts.release();
		b_sts.copy!(Copy.hostToDevice);
		// need shared memory for each block, so that threads can collaboratively scan each block tile
		q.enqueue!(deviceScan!(addOp!T, T, block_size, N_blocks, N))
				  ([N_blocks,1,1],[block_size,1,1],SharedBlockDevice!(T, block_size).sizeof)
				  (b_x,b_res,b_sts);
    	b_res.copy!(Copy.deviceToHost);
		if (iter == n_iter - 1 && print_res)
			writeln(res);
		foreach(i; 0 .. N) {
			enforce(isClose(res[i], ans[i]));
			res[i] = 0;
		}	
    	b_res.copy!(Copy.hostToDevice);
	}
	writeln("final sum: ", res[N - 1]); 
}


void run_doc_kernel() {
	enum size_t N = 128;
    float c = 5.0;
    float[N] res, x;
    foreach (i; 0 .. N)
    {
        x[i] = i;
    }

	Platform.initialise();

    auto devs = Platform.getDevices(theAllocator);
    auto dev   = devs[0];
    auto ctx   = Context(dev); scope(exit) ctx.detach();

    // Change the file to match your GPU.
    Program.globalProgram = Program.fromFile("kernels_cuda800_64.ptx");
    auto q = Queue(false);

    Buffer!(float) b_res, b_x;
    b_res =  Buffer!(float)(res[]); scope(exit) b_res.release();
    b_x   =  Buffer!(float)(x[]);   scope(exit) b_x.release();

    b_x.copy!(Copy.hostToDevice);

    q.enqueue!(mykernel)
              ([N,1,1],[1,1,1])
              (b_res,b_x,c);
    b_res.copy!(Copy.deviceToHost);

	foreach(i; 0 .. N)
		enforce(res[i] == x[i] + c);
	writeln(res[]);
}

void run_saxpy() {
	enum size_t N = 128;
    float alpha = 5.0;
    float[N] res, x,y;
    foreach (i; 0 .. N)
    {
        x[i] = N - i;
        y[i] = i * i;
    }

	Platform.initialise();

    auto devs = Platform.getDevices(theAllocator);
    auto dev   = devs[0];
    auto ctx   = Context(dev); scope(exit) ctx.detach();

    // Change the file to match your GPU.
    Program.globalProgram = Program.fromFile("kernels_cuda800_64.ptx");
    auto q = Queue(false);

    Buffer!(float) b_res, b_x, b_y;
    b_res =  Buffer!(float)(res[]); scope(exit) b_res.release();
    b_x   =  Buffer!(float)(x[]);   scope(exit) b_x.release();
    b_y   =  Buffer!(float)(y[]);   scope(exit) b_y.release();

    b_x.copy!(Copy.hostToDevice);
    b_y.copy!(Copy.hostToDevice);

    q.enqueue!(saxpy)
              ([N,1,1],[1,1,1])
              (b_res,alpha,b_x,b_y, N);
    b_res.copy!(Copy.deviceToHost);

	foreach(i; 0 .. N)
		enforce(res[i] == alpha * x[i] + y[i]);
	writeln(res[]);
}
